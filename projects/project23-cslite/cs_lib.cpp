#include "cs_lib.h"

#include <random>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>

/*
==========================
==========================
*/
static std::mt19937 & util_rng() {
    thread_local std::mt19937 rng( 1234u );
    return rng;
}

/*
==========================
==========================
*/
float random_uniform() {
    std::uniform_real_distribution<float> dist( 0.0f, 1.0f );
    return dist( util_rng() );
}

/*
==========================
==========================
*/
float random_uniform( float min, float max ) {
    std::uniform_real_distribution<float> dist( min, max );
    return dist( util_rng() );
}

/*
==========================
==========================
*/
float random_normal() {
    std::normal_distribution<float> dist( 0.0f, 1.0f );
    return dist( util_rng() );
}

/*
==========================
==========================
*/
int random_int( int max ) {
    std::uniform_int_distribution<int> dist( 0, max - 1 );
    return dist( util_rng() );
}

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
    assert( alignment != 0 && ( alignment & ( alignment - 1 ) ) == 0 ); // power of two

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
