#pragma once

#include "editor/ed_state.h"

/*
===============================================================================
RTSEditor Dear ImGui Panels (Menu Bar, Tool Palette, Map Inspector, Status Bar)
===============================================================================
*/
void editor_draw_ui( EditorState & ed, int screenW, int screenH, int32_t hoverBx, int32_t hoverBy );
