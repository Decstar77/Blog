#include "net/rt_lockstep.h"

#include <cstring>

enum NetMsgType : uint8_t {
    NetMsg_LobbyAssign = 1,
    NetMsg_StartMatch = 2,
    NetMsg_TurnPacket = 3,
};

/*
==========================
Explicit little-endian binary writer/reader
==========================
*/
struct ByteWriter {
    uint8_t * buf;
    uint16_t  cap;
    uint16_t  pos;
    bool      overflow;
};

static void bw_u8( ByteWriter & w, uint8_t v ) {
    if ( w.pos + 1 > w.cap ) {
        w.overflow = true;
        return;
    }
    w.buf[w.pos++] = v;
}

static void bw_u16( ByteWriter & w, uint16_t v ) {
    if ( w.pos + 2 > w.cap ) {
        w.overflow = true;
        return;
    }
    w.buf[w.pos++] = (uint8_t) ( v & 0xFFu );
    w.buf[w.pos++] = (uint8_t) ( ( v >> 8 ) & 0xFFu );
}

static void bw_u32( ByteWriter & w, uint32_t v ) {
    if ( w.pos + 4 > w.cap ) {
        w.overflow = true;
        return;
    }
    w.buf[w.pos++] = (uint8_t) ( v & 0xFFu );
    w.buf[w.pos++] = (uint8_t) ( ( v >> 8 ) & 0xFFu );
    w.buf[w.pos++] = (uint8_t) ( ( v >> 16 ) & 0xFFu );
    w.buf[w.pos++] = (uint8_t) ( ( v >> 24 ) & 0xFFu );
}

struct ByteReader {
    const uint8_t * buf;
    uint16_t        size;
    uint16_t        pos;
    bool            underflow;
};

static uint8_t br_u8( ByteReader & r ) {
    if ( r.pos + 1 > r.size ) {
        r.underflow = true;
        return 0;
    }
    return r.buf[r.pos++];
}

static uint16_t br_u16( ByteReader & r ) {
    if ( r.pos + 2 > r.size ) {
        r.underflow = true;
        return 0;
    }
    uint16_t v = (uint16_t) r.buf[r.pos] | ( (uint16_t) r.buf[r.pos + 1] << 8 );
    r.pos += 2;
    return v;
}

static uint32_t br_u32( ByteReader & r ) {
    if ( r.pos + 4 > r.size ) {
        r.underflow = true;
        return 0;
    }
    uint32_t v = (uint32_t) r.buf[r.pos] |
                 ( (uint32_t) r.buf[r.pos + 1] << 8 ) |
                 ( (uint32_t) r.buf[r.pos + 2] << 16 ) |
                 ( (uint32_t) r.buf[r.pos + 3] << 24 );
    r.pos += 4;
    return v;
}

/*
==========================
==========================
*/
static void lockstep_prepare_match( LockstepSession & ls, SimState & sim, uint32_t seed, uint8_t playerCount, uint8_t turnDelay, const MapAsset * customMap = nullptr ) {
    ls.matchSeed = seed;
    ls.playerCount = playerCount;
    ls.turnDelay = turnDelay;
    ls.currentTurn = 0;
    ls.subTickInTurn = 0;
    ls.sentTurnForCurrent = false;
    ls.waitingForPeers = false;
    ls.waitingPlayerMask = 0;
    ls.pendingCmdCount = 0;
    ls.desyncDetected = false;
    ls.desyncTurn = 0;
    ls.desyncLocalHash = 0;
    ls.desyncRemoteHash = 0;

    memset( ls.ring, 0, sizeof( ls.ring ) );
    memset( ls.localHashAtTurn, 0, sizeof( ls.localHashAtTurn ) );
    memset( ls.localHashValid, 0, sizeof( ls.localHashValid ) );

    if ( customMap != nullptr ) {
        sim_init_from_map( sim, *customMap, seed, playerCount );
    } else {
        sim_init_skirmish( sim, seed, playerCount );
    }

    // Pre-confirm initial turns [0 .. turnDelay - 1] with empty commands so simulation starts smoothly without initial stall
    for ( uint32_t t = 0; t < (uint32_t) turnDelay; ++t ) {
        TurnSlot & slot = ls.ring[t % LOCKSTEP_RING_SIZE];
        slot.turnNumber = t;
        for ( uint8_t p = 0; p < playerCount; ++p ) {
            slot.players[p].received = true;
            slot.players[p].cmdCount = 0;
        }
    }

    ls.localHashAtTurn[0] = sim.lastStateHash;
    ls.localHashValid[0] = true;
    ls.phase = Lockstep_Running;
}

/*
==========================
==========================
*/
LockstepSession * lockstep_create( Arena & permArena ) {
    return arena_push<LockstepSession>( permArena );
}

/*
==========================
==========================
*/
void lockstep_init( LockstepSession & ls ) {
    memset( &ls, 0, sizeof( LockstepSession ) );
}

/*
==========================
==========================
*/
void lockstep_shutdown( LockstepSession & ls ) {
    net_transport_destroy( ls.transport );
    memset( &ls, 0, sizeof( LockstepSession ) );
}

/*
==========================
==========================
*/
bool lockstep_start_solo( LockstepSession & ls, SimState & sim, uint32_t seed ) {
    lockstep_shutdown( ls );
    ls.transport = net_transport_create_local();
    ls.transport.host( ls.transport.ctx, 0, 1 );
    ls.soloMode = true;
    ls.isHost = true;
    ls.localPlayerId = 0;
    ls.peerConnected[0] = true;
    ls.peerConnected[1] = true;

    lockstep_prepare_match( ls, sim, seed, 2, 0 );
    return true;
}

/*
==========================
==========================
*/
bool lockstep_start_solo_map( LockstepSession & ls, SimState & sim, const MapAsset & asset, uint32_t seed ) {
    lockstep_shutdown( ls );
    ls.transport = net_transport_create_local();
    ls.transport.host( ls.transport.ctx, 0, 1 );
    ls.soloMode = true;
    ls.isHost = true;
    ls.localPlayerId = 0;
    ls.peerConnected[0] = true;
    ls.peerConnected[1] = true;

    uint8_t players = asset.startCount >= 2 ? asset.startCount : 2;
    lockstep_prepare_match( ls, sim, seed, players, 0, &asset );
    return true;
}

/*
==========================
==========================
*/
bool lockstep_host_enet( LockstepSession & ls, uint16_t port, uint8_t maxPlayers ) {
    lockstep_shutdown( ls );
    if ( maxPlayers < 2 ) {
        maxPlayers = 2;
    }
    if ( maxPlayers > MAX_PLAYERS ) {
        maxPlayers = MAX_PLAYERS;
    }

    ls.transport = net_transport_create_enet();
    if ( !ls.transport.host( ls.transport.ctx, port, maxPlayers - 1 ) ) {
        lockstep_shutdown( ls );
        return false;
    }
    ls.soloMode = false;
    ls.isHost = true;
    ls.localPlayerId = 0;
    ls.playerCount = 1;
    ls.peerConnected[0] = true;
    ls.phase = Lockstep_LobbyHost;
    return true;
}

/*
==========================
==========================
*/
bool lockstep_join_enet( LockstepSession & ls, const char * address, uint16_t port ) {
    lockstep_shutdown( ls );
    ls.transport = net_transport_create_enet();
    if ( !ls.transport.join( ls.transport.ctx, address, port ) ) {
        lockstep_shutdown( ls );
        return false;
    }
    ls.soloMode = false;
    ls.isHost = false;
    ls.localPlayerId = 1;
    ls.phase = Lockstep_LobbyJoining;
    return true;
}

/*
==========================
==========================
*/
bool lockstep_host_start_match( LockstepSession & ls, SimState & sim, uint32_t seed ) {
    if ( !ls.isHost || ls.phase != Lockstep_LobbyHost ) {
        return false;
    }

    uint8_t activeCount = 1;
    for ( uint8_t p = 1; p < MAX_PLAYERS; ++p ) {
        if ( ls.peerConnected[p] ) {
            activeCount = p + 1;
        }
    }
    if ( activeCount < 2 ) {
        return false; // need at least 2 players for multiplayer match
    }

    uint8_t pkt[16];
    ByteWriter w = { pkt, sizeof( pkt ), 0, false };
    bw_u8( w, NetMsg_StartMatch );
    bw_u32( w, seed );
    bw_u8( w, activeCount );
    bw_u8( w, (uint8_t) DEFAULT_TURN_DELAY );

    ls.transport.send_reliable( ls.transport.ctx, NET_PEER_BROADCAST, pkt, w.pos );
    lockstep_prepare_match( ls, sim, seed, activeCount, (uint8_t) DEFAULT_TURN_DELAY );
    return true;
}

/*
==========================
==========================
*/
void lockstep_queue_command( LockstepSession & ls, const SimCommand & cmd ) {
    if ( ls.phase != Lockstep_Running ) {
        return;
    }
    if ( ls.pendingCmdCount < MAX_CMDS_PER_TURN ) {
        ls.pendingCmds[ls.pendingCmdCount++] = cmd;
    }
}

/*
==========================
Verify remote hash against our recorded local hash for the same turn
==========================
*/
static void lockstep_check_hash( LockstepSession & ls, uint32_t hashTurn, uint8_t remotePlayerId, uint32_t remoteHash ) {
    TurnSlot & slot = ls.ring[hashTurn % LOCKSTEP_RING_SIZE];
    if ( slot.turnNumber == hashTurn ) {
        slot.hashRecorded[remotePlayerId] = true;
        slot.reportedHash[remotePlayerId] = remoteHash;
    }

    uint32_t idx = hashTurn % LOCKSTEP_RING_SIZE;
    if ( ls.localHashValid[idx] && hashTurn <= ls.currentTurn && !ls.desyncDetected ) {
        uint32_t localH = ls.localHashAtTurn[idx];
        if ( localH != remoteHash ) {
            ls.desyncDetected = true;
            ls.desyncTurn = hashTurn;
            ls.desyncLocalHash = localH;
            ls.desyncRemoteHash = remoteHash;
        }
    }
}

/*
==========================
Serialize and broadcast local player's turn packet for targetTurn
==========================
*/
static void lockstep_send_local_turn( LockstepSession & ls, const SimState & sim, uint32_t targetTurn ) {
    uint32_t slotIdx = targetTurn % LOCKSTEP_RING_SIZE;
    TurnSlot & slot = ls.ring[slotIdx];
    if ( slot.turnNumber != targetTurn ) {
        memset( &slot, 0, sizeof( TurnSlot ) );
        slot.turnNumber = targetTurn;
    }

    // Store locally
    TurnPlayerData & localData = slot.players[ls.localPlayerId];
    localData.received = true;
    localData.cmdCount = ls.pendingCmdCount;
    for ( uint8_t i = 0; i < ls.pendingCmdCount; ++i ) {
        localData.cmds[i] = ls.pendingCmds[i];
    }

    // In solo mode, P1 is controlled locally too (empty commands unless switched via Tab)
    if ( ls.soloMode ) {
        for ( uint8_t p = 0; p < ls.playerCount; ++p ) {
            if ( p != ls.localPlayerId ) {
                slot.players[p].received = true;
                slot.players[p].cmdCount = 0;
            }
        }
        ls.pendingCmdCount = 0;
        return;
    }

    // Serialize packet: header + hash of currentTurn + commands
    uint8_t buf[NET_MAX_PACKET_SIZE];
    ByteWriter w = { buf, sizeof( buf ), 0, false };
    bw_u8( w, NetMsg_TurnPacket );
    bw_u32( w, targetTurn );
    bw_u8( w, ls.localPlayerId );
    bw_u32( w, ls.currentTurn );
    bw_u32( w, sim.lastStateHash );
    bw_u8( w, ls.pendingCmdCount );

    for ( uint8_t i = 0; i < ls.pendingCmdCount; ++i ) {
        const SimCommand & c = ls.pendingCmds[i];
        bw_u8( w, (uint8_t) c.type );
        bw_u8( w, c.playerId );
        bw_u8( w, c.flags );
        bw_u8( w, c.param );
        bw_u32( w, (uint32_t) c.targetX );
        bw_u32( w, (uint32_t) c.targetY );
        bw_u16( w, c.targetEntity.index );
        bw_u16( w, c.targetEntity.gen );
        bw_u16( w, c.targetResourceIdx );
        uint16_t cnt = c.entityCount < MAX_CMD_ENTITIES ? c.entityCount : MAX_CMD_ENTITIES;
        bw_u16( w, cnt );
        for ( uint16_t e = 0; e < cnt; ++e ) {
            bw_u16( w, c.entities[e].index );
            bw_u16( w, c.entities[e].gen );
        }
    }

    if ( !w.overflow ) {
        ls.transport.send_reliable( ls.transport.ctx, NET_PEER_BROADCAST, buf, w.pos );
    }
    ls.pendingCmdCount = 0;
}

/*
==========================
Parse incoming NetMsg_TurnPacket
==========================
*/
static void lockstep_handle_turn_packet( LockstepSession & ls, uint8_t fromPeer, const uint8_t * data, uint16_t size ) {
    ByteReader r = { data, size, 1, false }; // skip msg type byte
    uint32_t targetTurn = br_u32( r );
    uint8_t playerId = br_u8( r );
    uint32_t hashTurn = br_u32( r );
    uint32_t hashVal = br_u32( r );
    uint8_t cmdCount = br_u8( r );

    if ( r.underflow || playerId >= MAX_PLAYERS || cmdCount > MAX_CMDS_PER_TURN ) {
        return;
    }

    // Star-topology relay for 3-4 player games: host forwards client turn packets to other clients
    if ( ls.isHost && ls.playerCount > 2 ) {
        for ( uint8_t p = 1; p < ls.playerCount; ++p ) {
            if ( p != fromPeer && ls.peerConnected[p] ) {
                ls.transport.send_reliable( ls.transport.ctx, p, data, size );
            }
        }
    }

    uint32_t slotIdx = targetTurn % LOCKSTEP_RING_SIZE;
    TurnSlot & slot = ls.ring[slotIdx];
    if ( slot.turnNumber != targetTurn ) {
        memset( &slot, 0, sizeof( TurnSlot ) );
        slot.turnNumber = targetTurn;
    }

    TurnPlayerData & pd = slot.players[playerId];
    pd.cmdCount = cmdCount;
    for ( uint8_t i = 0; i < cmdCount; ++i ) {
        SimCommand & c = pd.cmds[i];
        memset( &c, 0, sizeof( SimCommand ) );
        c.type = (CmdType) br_u8( r );
        c.playerId = br_u8( r );
        c.flags = br_u8( r );
        c.param = br_u8( r );
        c.targetX = (int32_t) br_u32( r );
        c.targetY = (int32_t) br_u32( r );
        c.targetEntity.index = br_u16( r );
        c.targetEntity.gen = br_u16( r );
        c.targetResourceIdx = br_u16( r );
        uint16_t cnt = br_u16( r );
        if ( cnt > MAX_CMD_ENTITIES ) {
            cnt = MAX_CMD_ENTITIES;
        }
        c.entityCount = cnt;
        for ( uint16_t e = 0; e < cnt; ++e ) {
            c.entities[e].index = br_u16( r );
            c.entities[e].gen = br_u16( r );
        }
    }

    if ( !r.underflow ) {
        pd.received = true;
        lockstep_check_hash( ls, hashTurn, playerId, hashVal );
    }
}

/*
==========================
Poll transport for lobby events and turn packets
==========================
*/
void lockstep_poll_network( LockstepSession & ls, SimState & sim ) {
    if ( !ls.transport.poll || !ls.transport.ctx ) {
        return;
    }

    NetEvent ev = {};
    while ( ls.transport.poll( ls.transport.ctx, &ev ) ) {
        if ( ev.kind == NetEvent_Connected ) {
            if ( ls.isHost && ev.peerId > 0 && ev.peerId < MAX_PLAYERS ) {
                ls.peerConnected[ev.peerId] = true;
                // Recalculate lobby count
                uint8_t count = 1;
                for ( uint8_t p = 1; p < MAX_PLAYERS; ++p ) {
                    if ( ls.peerConnected[p] ) {
                        count++;
                    }
                }
                ls.playerCount = count;

                // Send LobbyAssign to new peer
                uint8_t pkt[8];
                ByteWriter w = { pkt, sizeof( pkt ), 0, false };
                bw_u8( w, NetMsg_LobbyAssign );
                bw_u8( w, ev.peerId );
                bw_u8( w, ls.playerCount );
                ls.transport.send_reliable( ls.transport.ctx, ev.peerId, pkt, w.pos );
            } else if ( !ls.isHost ) {
                ls.peerConnected[0] = true;
            }
        } else if ( ev.kind == NetEvent_Disconnected ) {
            if ( ev.peerId < MAX_PLAYERS ) {
                ls.peerConnected[ev.peerId] = false;
            }
        } else if ( ev.kind == NetEvent_Packet && ev.size > 0 ) {
            NetMsgType msgType = (NetMsgType) ev.data[0];
            if ( msgType == NetMsg_LobbyAssign && !ls.isHost ) {
                ByteReader r = { ev.data, ev.size, 1, false };
                uint8_t assignedId = br_u8( r );
                uint8_t pCount = br_u8( r );
                if ( !r.underflow ) {
                    ls.localPlayerId = assignedId;
                    ls.playerCount = pCount;
                    ls.phase = Lockstep_LobbyClientReady;
                }
            } else if ( msgType == NetMsg_StartMatch && !ls.isHost ) {
                ByteReader r = { ev.data, ev.size, 1, false };
                uint32_t seed = br_u32( r );
                uint8_t pCount = br_u8( r );
                uint8_t delay = br_u8( r );
                if ( !r.underflow ) {
                    lockstep_prepare_match( ls, sim, seed, pCount, delay );
                }
            } else if ( msgType == NetMsg_TurnPacket && ls.phase == Lockstep_Running ) {
                lockstep_handle_turn_packet( ls, ev.peerId, ev.data, ev.size );
            }
        }
    }
}

/*
==========================
Attempt to advance simulation by 1 tick.
Returns true if simulation advanced, false if stalled waiting for peer turn packets.
==========================
*/
bool lockstep_try_step( LockstepSession & ls, SimState & sim, Arena & scratch ) {
    if ( ls.phase != Lockstep_Running ) {
        return false;
    }

    // At the beginning of each turn, broadcast our commands for (currentTurn + turnDelay)
    if ( ls.subTickInTurn == 0 && !ls.sentTurnForCurrent ) {
        lockstep_send_local_turn( ls, sim, ls.currentTurn + ls.turnDelay );
        ls.sentTurnForCurrent = true;
    }

    // On subTick 0, verify all players' packets for currentTurn have arrived
    TurnSlot & slot = ls.ring[ls.currentTurn % LOCKSTEP_RING_SIZE];
    if ( ls.subTickInTurn == 0 ) {
        uint8_t missingMask = 0;
        for ( uint8_t p = 0; p < ls.playerCount; ++p ) {
            if ( slot.turnNumber != ls.currentTurn || !slot.players[p].received ) {
                missingMask |= (uint8_t) ( 1u << p );
            }
        }
        if ( missingMask != 0 ) {
            ls.waitingForPeers = true;
            ls.waitingPlayerMask = missingMask;
            return false;
        }
        ls.waitingForPeers = false;
        ls.waitingPlayerMask = 0;

        // Collect all commands for this turn in player order and execute on subTick 0
        int32_t totalCmds = 0;
        for ( uint8_t p = 0; p < ls.playerCount; ++p ) {
            const TurnPlayerData & pd = slot.players[p];
            for ( uint8_t c = 0; c < pd.cmdCount; ++c ) {
                ls.execCmdBuf[totalCmds++] = pd.cmds[c];
            }
        }
        sim_step( sim, scratch, ls.execCmdBuf, totalCmds );
    } else {
        // Subsequent sub-ticks inside the same lockstep turn run with no new commands
        sim_step( sim, scratch, nullptr, 0 );
    }

    ls.subTickInTurn++;
    if ( ls.subTickInTurn >= (uint32_t) TICKS_PER_TURN ) {
        ls.subTickInTurn = 0;
        ls.currentTurn++;
        ls.sentTurnForCurrent = false;

        // Record local state hash at the exact turn boundary
        uint32_t hIdx = ls.currentTurn % LOCKSTEP_RING_SIZE;
        ls.localHashAtTurn[hIdx] = sim.lastStateHash;
        ls.localHashValid[hIdx] = true;

        // Check if any remote player already reported a hash for this turn
        TurnSlot & hSlot = ls.ring[hIdx];
        if ( hSlot.turnNumber == ls.currentTurn && !ls.desyncDetected ) {
            for ( uint8_t p = 0; p < ls.playerCount; ++p ) {
                if ( p != ls.localPlayerId && hSlot.hashRecorded[p] && hSlot.reportedHash[p] != sim.lastStateHash ) {
                    ls.desyncDetected = true;
                    ls.desyncTurn = ls.currentTurn;
                    ls.desyncLocalHash = sim.lastStateHash;
                    ls.desyncRemoteHash = hSlot.reportedHash[p];
                    break;
                }
            }
        }
    }

    return true;
}

/*
==========================
==========================
*/
uint32_t lockstep_max_rtt_ms( const LockstepSession & ls ) {
    if ( ls.soloMode || !ls.transport.peer_rtt_ms || !ls.transport.ctx ) {
        return 0;
    }
    uint32_t best = 0;
    for ( uint8_t p = 0; p < MAX_PLAYERS; ++p ) {
        if ( p != ls.localPlayerId && ls.peerConnected[p] ) {
            uint32_t rtt = ls.transport.peer_rtt_ms( ls.transport.ctx, p );
            if ( rtt > best ) {
                best = rtt;
            }
        }
    }
    return best;
}
