#include "core/rt_fixed.h"

/*
==========================
Exact integer square root (binary restoring algorithm, deterministic across all CPUs)
==========================
*/
uint64_t isqrt64( uint64_t n ) {
    if ( n == 0 ) {
        return 0;
    }

    uint64_t res = 0;
    uint64_t bit = 1ULL << 62;

    while ( bit > n ) {
        bit >>= 2;
    }

    while ( bit != 0 ) {
        if ( n >= res + bit ) {
            n -= res + bit;
            res = ( res >> 1 ) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }

    return res;
}

/*
==========================
==========================
*/
Fixed fx_sqrt( Fixed a ) {
    if ( a.raw <= 0 ) {
        return FX_ZERO;
    }
    uint64_t scaled = (uint64_t) a.raw << FX_SHIFT;
    return { (int32_t) isqrt64( scaled ) };
}

/*
==========================
0=E, 1=SE, 2=S, 3=SW, 4=W, 5=NW, 6=N, 7=NE
tan(22.5 deg) ~= 0.41421356 ~= 27146 / 65536
==========================
*/
uint8_t fxv_facing8( FixVec2 v ) {
    int64_t ax = v.x.raw < 0 ? -(int64_t) v.x.raw : (int64_t) v.x.raw;
    int64_t ay = v.y.raw < 0 ? -(int64_t) v.y.raw : (int64_t) v.y.raw;

    if ( ax == 0 && ay == 0 ) {
        return 2; // default south
    }

    // Compare ay vs ax * tan(22.5) and ax vs ay * tan(22.5)
    constexpr int64_t TAN_22_5 = 27146;
    bool mostlyHorizontal = ( ay * FX_ONE ) < ( ax * TAN_22_5 );
    bool mostlyVertical = ( ax * FX_ONE ) < ( ay * TAN_22_5 );

    if ( mostlyHorizontal ) {
        return v.x.raw >= 0 ? 0 : 4;
    }
    if ( mostlyVertical ) {
        return v.y.raw >= 0 ? 2 : 6;
    }
    if ( v.x.raw >= 0 ) {
        return v.y.raw >= 0 ? 1 : 7;
    } else {
        return v.y.raw >= 0 ? 3 : 5;
    }
}

/*
==========================
SplitMix32 helper for seeding xoshiro128++
==========================
*/
static uint32_t splitmix32( uint32_t & x ) {
    uint32_t z = ( x += 0x9e3779b9u );
    z = ( z ^ ( z >> 16 ) ) * 0x85ebca6bu;
    z = ( z ^ ( z >> 13 ) ) * 0xc2b2ae35u;
    return z ^ ( z >> 16 );
}

/*
==========================
==========================
*/
static inline uint32_t rotl32( uint32_t x, int k ) {
    return ( x << k ) | ( x >> ( 32 - k ) );
}

/*
==========================
==========================
*/
void sim_rng_seed( SimRng & rng, uint32_t seed ) {
    uint32_t x = seed == 0 ? 0x12345678u : seed;
    rng.s[0] = splitmix32( x );
    rng.s[1] = splitmix32( x );
    rng.s[2] = splitmix32( x );
    rng.s[3] = splitmix32( x );
}

/*
==========================
==========================
*/
uint32_t sim_rng_next( SimRng & rng ) {
    uint32_t result = rotl32( rng.s[0] + rng.s[3], 7 ) + rng.s[0];
    uint32_t t = rng.s[1] << 9;

    rng.s[2] ^= rng.s[0];
    rng.s[3] ^= rng.s[1];
    rng.s[1] ^= rng.s[2];
    rng.s[0] ^= rng.s[3];
    rng.s[2] ^= t;
    rng.s[3] = rotl32( rng.s[3], 11 );

    return result;
}

/*
==========================
==========================
*/
uint32_t sim_rng_range( SimRng & rng, uint32_t maxExclusive ) {
    if ( maxExclusive == 0 ) {
        return 0;
    }
    return (uint32_t) ( ( (uint64_t) sim_rng_next( rng ) * (uint64_t) maxExclusive ) >> 32 );
}
