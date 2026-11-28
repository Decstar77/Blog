#include "cs_game.h"

#include "raylib.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

/*
==========================
==========================
*/
static PlayerAction dummy_action( const CSGame & cs, int playerNumber ) {
    const Player & self = cs.players[ playerNumber ];
    PlayerAction a = {};
    if ( self.health <= 0 ) {
        return a;
    }

    // Aim toward the nearest alive enemy
    float bestDistSq = 1e30f;
    const Player * target = nullptr;
    for ( int i = 0; i < cs.playerCount; i++ ) {
        const Player & p = cs.players[ i ];
        if ( p.team == self.team || p.health <= 0 ) {
            continue;
        }
        float dx = p.pos.x - self.pos.x;
        float dy = p.pos.y - self.pos.y;
        float distSq = dx * dx + dy * dy;
        if ( distSq < bestDistSq ) {
            bestDistSq = distSq;
            target = &p;
        }
    }

    if ( target != nullptr ) {
        a.rotation = cs_turn_toward( self.rotation, atan2f( target->pos.y - self.pos.y, target->pos.x - self.pos.x ) );
    }
    return a;
}


/*
==========================
==========================
 */
int main() {
    CSGame cs;
    cs_new_game( cs, MapId::Pillars, CS_MAX_PLAYERS_PER_TEAM );

    InitWindow( CS_MAP_WIDTH * CS_TILE_PIXELS, CS_MAP_HEIGHT * CS_TILE_PIXELS, "CS Lite" );
    SetTargetFPS( 144 );

    // Fixed-step simulation, render as fast as allowed
    float accumulator = 0.0f;
    while ( !WindowShouldClose() ) {
        if ( IsKeyPressed( KEY_R ) ) {
            cs_new_game( cs, cs.map.id, cs.playersPerTeam );
        } else if ( IsKeyPressed( KEY_ONE ) ) {
            cs_new_game( cs, MapId::Empty, cs.playersPerTeam );
        } else if ( IsKeyPressed( KEY_TWO ) ) {
            cs_new_game( cs, MapId::Pillars, cs.playersPerTeam );
        } else if ( IsKeyPressed( KEY_THREE ) ) {
            cs_new_game( cs, MapId::Corridors, cs.playersPerTeam );
        } else if ( IsKeyPressed( KEY_MINUS ) && cs.playersPerTeam > 1 ) {
            cs_new_game( cs, cs.map.id, cs.playersPerTeam - 1 );
        } else if ( IsKeyPressed( KEY_EQUAL ) && cs.playersPerTeam < CS_MAX_PLAYERS_PER_TEAM ) {
            cs_new_game( cs, cs.map.id, cs.playersPerTeam + 1 );
        }

        accumulator += fminf( GetFrameTime(), 0.25f );
        while ( accumulator >= CS_DT ) {
            PlayerAction actions[ CS_MAX_PLAYERS ] = {};
            actions[ 0 ] = cs_input_from_keyboard( cs, 0 );
            for ( int i = 1; i < cs.playerCount; i++ ) {
                actions[ i ] = dummy_action( cs, i );
            }
            cs_step( cs, actions );
            accumulator -= CS_DT;
        }

        BeginDrawing();
        cs_render( cs );
        EndDrawing();
    }

    CloseWindow();
    cs_free( cs );
    return 0;
}
