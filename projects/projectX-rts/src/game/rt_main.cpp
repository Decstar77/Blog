#include "core/rt_defs.h"
#include "core/rt_memory.h"
#include "game/rt_hud.h"
#include "game/rt_input.h"
#include "game/rt_render.h"
#include "gfx/rt_camera.h"
#include "net/rt_lockstep.h"
#include "sim/rt_sim.h"

#include <raylib.h>

/*
==========================
==========================
*/
int main() {
    SetConfigFlags( FLAG_WINDOW_RESIZABLE );
    InitWindow( VIRTUAL_W * 2, VIRTUAL_H * 2, "ProjectX RTS — Pixel Brood War Prototype (ENet Lockstep)" );
    SetWindowMinSize( VIRTUAL_W, VIRTUAL_H );
    SetExitKey( KEY_NULL ); // Reserve ESC for cancelling orders/menus
    SetTargetFPS( 120 );

    Arena permArena = arena_create( MEGABYTES( 32 ) );
    Arena scratchArena = arena_create( MEGABYTES( 8 ) );

    SimState * sim = sim_create( permArena );
    LockstepSession * lockstep = lockstep_create( permArena );
    lockstep_init( *lockstep );

    RenderContext render = {};
    render_init( render );

    InputState * input = arena_push<InputState>( permArena );
    input_init( *input, 0 );

    GameCamera cam = {};
    HudState hud = {};
    hud_init( hud );

    double simAccumulator = 0.0;
    const double simStepSec = 1.0 / (double) SIM_TICK_RATE;

    while ( !WindowShouldClose() ) {
        float dt = GetFrameTime();
        if ( dt > 0.1f ) {
            dt = 0.1f;
        }

        Vector2 mouseVirtual = render_screen_to_virtual( GetMousePosition() );

        // Always poll network so lobby and lockstep stay responsive
        lockstep_poll_network( *lockstep, *sim );

        if ( hud.screen == AppScreen_InGame ) {
            bool hudConsumed = hud_update_ingame( hud, *sim, *lockstep, *input, cam, mouseVirtual, dt );
            if ( hud.screen == AppScreen_InGame ) {
                input_update( *input, cam, *sim, *lockstep, mouseVirtual, dt, hudConsumed );

                // Fixed-timestep deterministic simulation loop (20 Hz)
                simAccumulator += (double) dt;
                int stepsThisFrame = 0;
                while ( simAccumulator >= simStepSec && stepsThisFrame < 4 ) {
                    if ( lockstep_try_step( *lockstep, *sim, scratchArena ) ) {
                        simAccumulator -= simStepSec;
                        stepsThisFrame++;
                    } else {
                        // Waiting for remote peer turn packet — clamp accumulator so we don't burst-speed later
                        simAccumulator = simStepSec;
                        break;
                    }
                }

                float interpAlpha = (float) ( simAccumulator / simStepSec );
                if ( interpAlpha < 0.0f ) interpAlpha = 0.0f;
                if ( interpAlpha > 1.0f ) interpAlpha = 1.0f;

                render_update_vfx( render, *sim, dt );

                BeginTextureMode( render.canvas );
                render_world( render, *sim, *input, cam, interpAlpha, mouseVirtual );
                hud_draw_ingame( hud, render.sprites, *sim, *lockstep, *input, cam, mouseVirtual );
                EndTextureMode();
            }
        } else {
            simAccumulator = 0.0;
            BeginTextureMode( render.canvas );
            hud_update_and_draw_menu( hud, *lockstep, *sim, *input, cam, mouseVirtual, dt );
            EndTextureMode();
        }

        BeginDrawing();
        render_present( render );
        EndDrawing();
    }

    lockstep_shutdown( *lockstep );
    render_shutdown( render );
    arena_free( scratchArena );
    arena_free( permArena );
    CloseWindow();
    return 0;
}
