#include "core/rt_memory.h"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>

/*
==========================
==========================
*/
Arena arena_create( size_t sizeBytes ) {
    Arena arena = {};
    arena.base = malloc( sizeBytes );
    assert( arena.base != nullptr );
    arena.size = sizeBytes;
    arena.offset = 0;
    return arena;
}

/*
==========================
==========================
*/
void arena_free( Arena & arena ) {
    free( arena.base );
    arena = {};
}

/*
==========================
==========================
*/
void * arena_push( Arena & arena, size_t sizeBytes, size_t alignment ) {
    assert( arena.base != nullptr );
    assert( alignment != 0 && ( alignment & ( alignment - 1 ) ) == 0 );   // power of two

    uintptr_t start = (uintptr_t) arena.base + arena.offset;
    uintptr_t aligned = ( start + alignment - 1 ) & ~( (uintptr_t) alignment - 1 );
    size_t newOffset = ( aligned - (uintptr_t) arena.base ) + sizeBytes;

    assert( newOffset <= arena.size && "Arena out of memory" );
    if ( newOffset > arena.size ) {
        return nullptr;
    }

    arena.offset = newOffset;
    memset( (void *) aligned, 0, sizeBytes );
    return (void *) aligned;
}

/*
==========================
==========================
*/
void arena_reset( Arena & arena ) {
    arena.offset = 0;
}

/*
==========================
==========================
*/
ArenaMark arena_mark( const Arena & arena ) {
    ArenaMark mark = {};
    mark.offset = arena.offset;
    return mark;
}

/*
==========================
==========================
*/
void arena_restore( Arena & arena, ArenaMark mark ) {
    assert( mark.offset <= arena.offset );
    arena.offset = mark.offset;
}
