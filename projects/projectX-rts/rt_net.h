#pragma once

#include <cstdint>

/*
===============================================================================
Transport-agnostic networking interface (ENet now, Steam P2P later)
===============================================================================
*/
constexpr uint16_t NET_MAX_PACKET_SIZE = 4096;
constexpr uint8_t  NET_PEER_BROADCAST = 0xFFu;
constexpr uint16_t NET_DEFAULT_PORT = 7777;

enum NetEventKind : uint8_t {
    NetEvent_None = 0,
    NetEvent_Connected,
    NetEvent_Disconnected,
    NetEvent_Packet,
};

struct NetEvent {
    NetEventKind kind;
    uint8_t      peerId;
    uint16_t     size;
    uint8_t      data[NET_MAX_PACKET_SIZE];
};

struct NetTransport {
    void * ctx;

    bool     ( *host )( void * ctx, uint16_t port, int maxPeers );
    bool     ( *join )( void * ctx, const char * address, uint16_t port );
    void     ( *disconnect )( void * ctx );
    bool     ( *send_reliable )( void * ctx, uint8_t peerId, const void * data, uint16_t size );
    bool     ( *poll )( void * ctx, NetEvent * outEvent );
    int      ( *connected_peer_count )( void * ctx );
    uint32_t ( *peer_rtt_ms )( void * ctx, uint8_t peerId );
    void     ( *destroy )( void * ctx );
};

NetTransport net_transport_create_local();
NetTransport net_transport_create_enet();

inline void net_transport_destroy( NetTransport & t ) {
    if ( t.destroy && t.ctx ) {
        t.destroy( t.ctx );
    }
    t = {};
}
