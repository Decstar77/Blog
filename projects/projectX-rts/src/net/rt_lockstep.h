#pragma once

#include "core/rt_defs.h"
#include "net/rt_net.h"
#include "sim/rt_cmd.h"
#include "sim/rt_sim.h"

#include <cstdint>

/*
===============================================================================
Deterministic Lockstep Turn Coordinator & Lobby Protocol
===============================================================================
*/
constexpr uint32_t LOCKSTEP_RING_SIZE = 16;

enum LockstepPhase : uint8_t {
    Lockstep_Idle = 0,
    Lockstep_LobbyHost,
    Lockstep_LobbyJoining,
    Lockstep_LobbyClientReady,
    Lockstep_Running,
};

struct TurnPlayerData {
    bool        received;
    uint8_t     cmdCount;
    SimCommand  cmds[MAX_CMDS_PER_TURN];
};

struct TurnSlot {
    uint32_t        turnNumber;
    TurnPlayerData  players[MAX_PLAYERS];
    bool            hashRecorded[MAX_PLAYERS];
    uint32_t        reportedHash[MAX_PLAYERS];
};

struct LockstepSession {
    NetTransport    transport;
    LockstepPhase   phase;

    bool            soloMode;
    bool            isHost;
    uint8_t         localPlayerId;
    uint8_t         playerCount;
    uint8_t         turnDelay;
    uint32_t        matchSeed;

    bool            peerConnected[MAX_PLAYERS];

    // Lockstep turn state
    uint32_t        currentTurn;
    uint32_t        subTickInTurn; // 0 .. TICKS_PER_TURN-1
    bool            sentTurnForCurrent;
    bool            waitingForPeers;
    uint8_t         waitingPlayerMask;

    // Pending local commands queued during the current turn
    uint8_t         pendingCmdCount;
    SimCommand      pendingCmds[MAX_CMDS_PER_TURN];

    // Ring buffer of upcoming & recent turns
    TurnSlot        ring[LOCKSTEP_RING_SIZE];
    uint32_t        localHashAtTurn[LOCKSTEP_RING_SIZE];
    bool            localHashValid[LOCKSTEP_RING_SIZE];
    SimCommand      execCmdBuf[MAX_PLAYERS * MAX_CMDS_PER_TURN];

    // Desync tracking
    bool            desyncDetected;
    uint32_t        desyncTurn;
    uint32_t        desyncLocalHash;
    uint32_t        desyncRemoteHash;
};

LockstepSession * lockstep_create( Arena & permArena );
void    lockstep_init( LockstepSession & ls );
void    lockstep_shutdown( LockstepSession & ls );

bool    lockstep_start_solo( LockstepSession & ls, SimState & sim, uint32_t seed );
bool    lockstep_start_solo_map( LockstepSession & ls, SimState & sim, const MapAsset & asset, uint32_t seed );
bool    lockstep_host_enet( LockstepSession & ls, uint16_t port, uint8_t maxPlayers );
bool    lockstep_join_enet( LockstepSession & ls, const char * address, uint16_t port );
bool    lockstep_host_start_match( LockstepSession & ls, SimState & sim, uint32_t seed );

void    lockstep_queue_command( LockstepSession & ls, const SimCommand & cmd );
void    lockstep_poll_network( LockstepSession & ls, SimState & sim );
bool    lockstep_try_step( LockstepSession & ls, SimState & sim, Arena & scratch );
uint32_t lockstep_max_rtt_ms( const LockstepSession & ls );
