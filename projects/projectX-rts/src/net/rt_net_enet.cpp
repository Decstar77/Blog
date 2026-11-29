#include "net/rt_net.h"

// Isolated translation unit for ENet (never mixed with raylib.h to avoid Win32 collisions)
#include <enet/enet.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

static std::atomic<int> g_enetRefCount { 0 };

static bool enet_acquire() {
    if ( g_enetRefCount.fetch_add( 1 ) == 0 ) {
        if ( enet_initialize() != 0 ) {
            g_enetRefCount.fetch_sub( 1 );
            return false;
        }
    }
    return true;
}

static void enet_release() {
    if ( g_enetRefCount.fetch_sub( 1 ) == 1 ) {
        enet_deinitialize();
    }
}

constexpr int MAX_ENET_PEERS = 4;

struct ENetCtx {
    ENetHost * host;
    ENetPeer * peers[MAX_ENET_PEERS]; // indexed by peerId (host uses 1..N, client uses 0)
    bool       isHost;
    bool       initialized;
};

/*
==========================
==========================
*/
static void enet_ctx_reset( ENetCtx * c ) {
    if ( c->host ) {
        for ( int i = 0; i < MAX_ENET_PEERS; ++i ) {
            if ( c->peers[i] ) {
                enet_peer_disconnect_now( c->peers[i], 0 );
                c->peers[i] = nullptr;
            }
        }
        enet_host_destroy( c->host );
        c->host = nullptr;
    }
    c->isHost = false;
}

/*
==========================
==========================
*/
static bool enet_backend_host( void * ctx, uint16_t port, int maxPeers ) {
    ENetCtx * c = (ENetCtx *) ctx;
    enet_ctx_reset( c );

    if ( !c->initialized ) {
        if ( !enet_acquire() ) {
            return false;
        }
        c->initialized = true;
    }

    if ( maxPeers < 1 ) {
        maxPeers = 1;
    }
    if ( maxPeers >= MAX_ENET_PEERS ) {
        maxPeers = MAX_ENET_PEERS - 1;
    }

    ENetAddress address = {};
    address.host = ENET_HOST_ANY;
    address.port = port;

    c->host = enet_host_create( &address, (size_t) maxPeers, 2, 0, 0 );
    if ( !c->host ) {
        return false;
    }
    c->isHost = true;
    return true;
}

/*
==========================
==========================
*/
static bool enet_backend_join( void * ctx, const char * addressStr, uint16_t port ) {
    ENetCtx * c = (ENetCtx *) ctx;
    enet_ctx_reset( c );

    if ( !c->initialized ) {
        if ( !enet_acquire() ) {
            return false;
        }
        c->initialized = true;
    }

    c->host = enet_host_create( nullptr, 1, 2, 0, 0 );
    if ( !c->host ) {
        return false;
    }

    ENetAddress address = {};
    if ( enet_address_set_host( &address, addressStr ) != 0 ) {
        enet_ctx_reset( c );
        return false;
    }
    address.port = port;

    ENetPeer * serverPeer = enet_host_connect( c->host, &address, 2, 0 );
    if ( !serverPeer ) {
        enet_ctx_reset( c );
        return false;
    }

    serverPeer->data = (void *) (uintptr_t) 0;
    c->peers[0] = serverPeer;
    c->isHost = false;
    return true;
}

/*
==========================
==========================
*/
static void enet_backend_disconnect( void * ctx ) {
    ENetCtx * c = (ENetCtx *) ctx;
    enet_ctx_reset( c );
}

/*
==========================
==========================
*/
static bool enet_backend_send_reliable( void * ctx, uint8_t peerId, const void * data, uint16_t size ) {
    ENetCtx * c = (ENetCtx *) ctx;
    if ( !c->host || !data || size == 0 ) {
        return false;
    }

    ENetPacket * pkt = enet_packet_create( data, size, ENET_PACKET_FLAG_RELIABLE );
    if ( !pkt ) {
        return false;
    }

    if ( peerId == NET_PEER_BROADCAST ) {
        enet_host_broadcast( c->host, 0, pkt );
    } else if ( peerId < MAX_ENET_PEERS && c->peers[peerId] != nullptr ) {
        if ( enet_peer_send( c->peers[peerId], 0, pkt ) != 0 ) {
            enet_packet_destroy( pkt );
            return false;
        }
    } else {
        enet_packet_destroy( pkt );
        return false;
    }

    enet_host_flush( c->host );
    return true;
}

/*
==========================
==========================
*/
static bool enet_backend_poll( void * ctx, NetEvent * outEvent ) {
    ENetCtx * c = (ENetCtx *) ctx;
    if ( !c->host || !outEvent ) {
        return false;
    }

    ENetEvent ev = {};
    if ( enet_host_service( c->host, &ev, 0 ) <= 0 ) {
        return false;
    }

    outEvent->kind = NetEvent_None;
    outEvent->peerId = 0;
    outEvent->size = 0;

    switch ( ev.type ) {
        case ENET_EVENT_TYPE_CONNECT: {
            if ( c->isHost ) {
                // Assign first available peer slot 1..MAX_ENET_PEERS-1
                int assigned = -1;
                for ( int i = 1; i < MAX_ENET_PEERS; ++i ) {
                    if ( c->peers[i] == nullptr ) {
                        assigned = i;
                        break;
                    }
                }
                if ( assigned < 0 ) {
                    enet_peer_disconnect_now( ev.peer, 0 );
                    return false;
                }
                ev.peer->data = (void *) (uintptr_t) assigned;
                c->peers[assigned] = ev.peer;
                outEvent->kind = NetEvent_Connected;
                outEvent->peerId = (uint8_t) assigned;
            } else {
                ev.peer->data = (void *) (uintptr_t) 0;
                c->peers[0] = ev.peer;
                outEvent->kind = NetEvent_Connected;
                outEvent->peerId = 0;
            }
            return true;
        }

        case ENET_EVENT_TYPE_DISCONNECT: {
            uint8_t pid = (uint8_t) (uintptr_t) ev.peer->data;
            if ( pid < MAX_ENET_PEERS && c->peers[pid] == ev.peer ) {
                c->peers[pid] = nullptr;
            }
            ev.peer->data = nullptr;
            outEvent->kind = NetEvent_Disconnected;
            outEvent->peerId = pid;
            return true;
        }

        case ENET_EVENT_TYPE_RECEIVE: {
            uint8_t pid = (uint8_t) (uintptr_t) ev.peer->data;
            uint16_t copySize = (uint16_t) ( ev.packet->dataLength < NET_MAX_PACKET_SIZE ? ev.packet->dataLength : NET_MAX_PACKET_SIZE );
            memcpy( outEvent->data, ev.packet->data, copySize );
            outEvent->kind = NetEvent_Packet;
            outEvent->peerId = pid;
            outEvent->size = copySize;
            enet_packet_destroy( ev.packet );
            return true;
        }

        default:
            return false;
    }
}

/*
==========================
==========================
*/
static int enet_backend_connected_peer_count( void * ctx ) {
    ENetCtx * c = (ENetCtx *) ctx;
    if ( !c->host ) {
        return 0;
    }
    int count = 0;
    for ( int i = 0; i < MAX_ENET_PEERS; ++i ) {
        if ( c->peers[i] && c->peers[i]->state == ENET_PEER_STATE_CONNECTED ) {
            count++;
        }
    }
    return count;
}

/*
==========================
==========================
*/
static uint32_t enet_backend_peer_rtt_ms( void * ctx, uint8_t peerId ) {
    ENetCtx * c = (ENetCtx *) ctx;
    if ( peerId < MAX_ENET_PEERS && c->peers[peerId] ) {
        return c->peers[peerId]->roundTripTime;
    }
    return 0;
}

/*
==========================
==========================
*/
static void enet_backend_destroy( void * ctx ) {
    ENetCtx * c = (ENetCtx *) ctx;
    enet_ctx_reset( c );
    if ( c->initialized ) {
        enet_release();
        c->initialized = false;
    }
    free( c );
}

/*
==========================
==========================
*/
NetTransport net_transport_create_enet() {
    ENetCtx * ctx = (ENetCtx *) calloc( 1, sizeof( ENetCtx ) );
    NetTransport t = {};
    t.ctx = ctx;
    t.host = enet_backend_host;
    t.join = enet_backend_join;
    t.disconnect = enet_backend_disconnect;
    t.send_reliable = enet_backend_send_reliable;
    t.poll = enet_backend_poll;
    t.connected_peer_count = enet_backend_connected_peer_count;
    t.peer_rtt_ms = enet_backend_peer_rtt_ms;
    t.destroy = enet_backend_destroy;
    return t;
}
