#include "net/rt_net.h"

#include <cstdlib>

struct LocalNetCtx {
    bool active;
};

static bool local_host( void * ctx, uint16_t port, int maxPeers ) {
    (void) port;
    (void) maxPeers;
    ( (LocalNetCtx *) ctx )->active = true;
    return true;
}

static bool local_join( void * ctx, const char * address, uint16_t port ) {
    (void) address;
    (void) port;
    ( (LocalNetCtx *) ctx )->active = true;
    return true;
}

static void local_disconnect( void * ctx ) {
    ( (LocalNetCtx *) ctx )->active = false;
}

static bool local_send_reliable( void * ctx, uint8_t peerId, const void * data, uint16_t size ) {
    (void) ctx;
    (void) peerId;
    (void) data;
    (void) size;
    return true;
}

static bool local_poll( void * ctx, NetEvent * outEvent ) {
    (void) ctx;
    (void) outEvent;
    return false;
}

static int local_connected_peer_count( void * ctx ) {
    (void) ctx;
    return 0;
}

static uint32_t local_peer_rtt_ms( void * ctx, uint8_t peerId ) {
    (void) ctx;
    (void) peerId;
    return 0;
}

static void local_destroy( void * ctx ) {
    free( ctx );
}

/*
==========================
==========================
*/
NetTransport net_transport_create_local() {
    LocalNetCtx * ctx = (LocalNetCtx *) calloc( 1, sizeof( LocalNetCtx ) );
    NetTransport t = {};
    t.ctx = ctx;
    t.host = local_host;
    t.join = local_join;
    t.disconnect = local_disconnect;
    t.send_reliable = local_send_reliable;
    t.poll = local_poll;
    t.connected_peer_count = local_connected_peer_count;
    t.peer_rtt_ms = local_peer_rtt_ms;
    t.destroy = local_destroy;
    return t;
}
