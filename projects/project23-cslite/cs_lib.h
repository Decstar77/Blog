#pragma once

struct Vec2 {
    float x;
    float y;
};

float   random_uniform(); // [0, 1]
float   random_uniform( float min, float max );
float   random_normal(); // [mean=0, std = 1]
int     random_int( int max );

#define KILOBYTES( x ) ( (size_t) ( x ) * 1024 )
#define MEGABYTES( x ) ( KILOBYTES( x ) * 1024 )
#define GIGABYTES( x ) ( MEGABYTES( x ) * 1024 )

/*
===============================================================================
===============================================================================
*/
struct Arena {
    void * base = nullptr;
    size_t size = 0;
    size_t offset = 0;
};

Arena arena_create( size_t sizeBytes );
void arena_free( Arena & arena );
void * arena_push( Arena & arena, size_t sizeBytes, size_t alignment = 16 ); // zeroed memory, asserts on overflow
void arena_reset( Arena & arena );

template <typename T>
inline T * arena_push( Arena & arena ) {
    return (T *) arena_push( arena, sizeof( T ), alignof( T ) );
}

template <typename T>
inline T * arena_push_array( Arena & arena, size_t count ) {
    return (T *) arena_push( arena, sizeof( T ) * count, alignof( T ) );
}
