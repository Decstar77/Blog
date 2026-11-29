#pragma once

#include "core/rt_defs.h"
#include "game/rt_input.h"
#include "gfx/rt_camera.h"
#include "gfx/rt_sprites.h"
#include "net/rt_lockstep.h"
#include "sim/rt_sim.h"

#include <raylib.h>

/*
===============================================================================
Brood War-Inspired Pixel HUD, Interactive Minimap & Multiplayer Lobby UI
===============================================================================
*/
enum AppScreen : uint8_t {
    AppScreen_Menu = 0,
    AppScreen_LobbyHost,
    AppScreen_LobbyJoin,
    AppScreen_InGame,
};

struct HudState {
    AppScreen   screen;
    char        joinIp[64];
    uint16_t    port;
    bool        editingIp;
    bool        draggingMinimap;
    char        statusMsg[128];
    float       statusTimer;
};

void    hud_init( HudState & hud );
void    hud_set_status( HudState & hud, const char * msg, float duration = 3.0f );

void    hud_update_and_draw_menu( HudState & hud, LockstepSession & ls, SimState & sim, InputState & input, GameCamera & cam, Vector2 mouseVirtual, float dt );
bool    hud_update_ingame( HudState & hud, const SimState & sim, LockstepSession & ls, InputState & input, GameCamera & cam, Vector2 mouseVirtual, float dt );
void    hud_draw_ingame( const HudState & hud, const SpriteBank & sprites, const SimState & sim, const LockstepSession & ls, const InputState & input, const GameCamera & cam, Vector2 mouseVirtual );
