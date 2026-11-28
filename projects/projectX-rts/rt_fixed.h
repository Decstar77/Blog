#pragma once

#include <cstdint>

constexpr int32_t FX_SHIFT = 16;
constexpr int32_t FX_ONE = 1 << FX_SHIFT;
constexpr int32_t FX_HALF = 1 << ( FX_SHIFT - 1 );

/*
===============================================================================
Q16.16 deterministic fixed-point scalar and 2D vector math
===============================================================================
*/
struct Fixed {
    int32_t raw;

    constexpr bool operator==( Fixed o ) const { return raw == o.raw; }
    constexpr bool operator!=( Fixed o ) const { return raw != o.raw; }
    constexpr bool operator<( Fixed o ) const { return raw < o.raw; }
    constexpr bool operator<=( Fixed o ) const { return raw <= o.raw; }
    constexpr bool operator>( Fixed o ) const { return raw > o.raw; }
    constexpr bool operator>=( Fixed o ) const { return raw >= o.raw; }

    constexpr Fixed operator+( Fixed o ) const { return { raw + o.raw }; }
    constexpr Fixed operator-( Fixed o ) const { return { raw - o.raw }; }
    constexpr Fixed operator-() const { return { -raw }; }

    Fixed & operator+=( Fixed o ) {
        raw += o.raw;
        return *this;
    }
    Fixed & operator-=( Fixed o ) {
        raw -= o.raw;
        return *this;
    }
};

constexpr Fixed fx_raw( int32_t r ) { return { r }; }
constexpr Fixed fx_from_int( int32_t v ) { return { v << FX_SHIFT }; }
constexpr int32_t fx_to_int( Fixed f ) { return f.raw >> FX_SHIFT; }
constexpr int32_t fx_round( Fixed f ) { return ( f.raw + FX_HALF ) >> FX_SHIFT; }

// Presentation/input boundary helpers ONLY (never call inside simulation logic)
inline Fixed fx_from_float( float f ) { return { (int32_t) ( f * (float) FX_ONE ) }; }
inline float fx_to_float( Fixed f ) { return (float) f.raw / (float) FX_ONE; }

constexpr Fixed FX_ZERO = { 0 };
constexpr Fixed FX_UNIT = { FX_ONE };

inline Fixed fx_mul( Fixed a, Fixed b ) {
    int64_t prod = (int64_t) a.raw * (int64_t) b.raw;
    return { (int32_t) ( prod >> FX_SHIFT ) };
}

inline Fixed fx_div( Fixed a, Fixed b ) {
    if ( b.raw == 0 ) {
        return { 0 };
    }
    int64_t num = (int64_t) a.raw << FX_SHIFT;
    return { (int32_t) ( num / (int64_t) b.raw ) };
}

inline Fixed fx_abs( Fixed a ) { return { a.raw < 0 ? -a.raw : a.raw }; }
inline Fixed fx_min( Fixed a, Fixed b ) { return a.raw < b.raw ? a : b; }
inline Fixed fx_max( Fixed a, Fixed b ) { return a.raw > b.raw ? a : b; }
inline Fixed fx_clamp( Fixed v, Fixed lo, Fixed hi ) { return fx_max( lo, fx_min( hi, v ) ); }

inline int64_t fx_sq_i64( Fixed v ) {
    int64_t r = (int64_t) v.raw;
    return r * r;
}

uint64_t    isqrt64( uint64_t n );
Fixed       fx_sqrt( Fixed a );

/*
===============================================================================
FixVec2
===============================================================================
*/
struct FixVec2 {
    Fixed x;
    Fixed y;

    constexpr bool operator==( FixVec2 o ) const { return x == o.x && y == o.y; }
    constexpr bool operator!=( FixVec2 o ) const { return !( *this == o ); }

    constexpr FixVec2 operator+( FixVec2 o ) const { return { x + o.x, y + o.y }; }
    constexpr FixVec2 operator-( FixVec2 o ) const { return { x - o.x, y - o.y }; }
    constexpr FixVec2 operator-() const { return { -x, -y }; }

    FixVec2 & operator+=( FixVec2 o ) {
        x += o.x;
        y += o.y;
        return *this;
    }
    FixVec2 & operator-=( FixVec2 o ) {
        x -= o.x;
        y -= o.y;
        return *this;
    }
};

constexpr FixVec2 fxv( Fixed x, Fixed y ) { return { x, y }; }
constexpr FixVec2 fxv_int( int32_t x, int32_t y ) { return { fx_from_int( x ), fx_from_int( y ) }; }
constexpr FixVec2 FXV_ZERO = { { 0 }, { 0 } };

inline FixVec2 fxv_scale( FixVec2 v, Fixed s ) {
    return { fx_mul( v.x, s ), fx_mul( v.y, s ) };
}

inline int64_t fxv_len_sq_i64( FixVec2 v ) {
    int64_t dx = (int64_t) v.x.raw;
    int64_t dy = (int64_t) v.y.raw;
    return dx * dx + dy * dy;
}

inline int64_t fxv_dist_sq_i64( FixVec2 a, FixVec2 b ) {
    int64_t dx = (int64_t) a.x.raw - (int64_t) b.x.raw;
    int64_t dy = (int64_t) a.y.raw - (int64_t) b.y.raw;
    return dx * dx + dy * dy;
}

inline Fixed fxv_len( FixVec2 v ) {
    uint64_t sq = (uint64_t) fxv_len_sq_i64( v );
    return { (int32_t) isqrt64( sq ) };
}

inline Fixed fxv_dist( FixVec2 a, FixVec2 b ) {
    return fxv_len( a - b );
}

inline FixVec2 fxv_normalize( FixVec2 v ) {
    Fixed len = fxv_len( v );
    if ( len.raw == 0 ) {
        return FXV_ZERO;
    }
    return { fx_div( v.x, len ), fx_div( v.y, len ) };
}

// Returns 0..7 facing direction (0=E, 1=SE, 2=S, 3=SW, 4=W, 5=NW, 6=N, 7=NE)
uint8_t fxv_facing8( FixVec2 v );

/*
===============================================================================
Deterministic simulation PRNG (xoshiro128++)
===============================================================================
*/
struct SimRng {
    uint32_t s[4];
};

void        sim_rng_seed( SimRng & rng, uint32_t seed );
uint32_t    sim_rng_next( SimRng & rng );
uint32_t    sim_rng_range( SimRng & rng, uint32_t maxExclusive );
