"""Shared Bridge++ runtime and C bindings. A context explicitly selects the library."""
module BridgePP

import Libdl
import ..Communication
import ..AbstractGaugefields_module: Gaugefields_4D, Gaugefields_4D_Bridge,
    _bridge_layout, bridge_buffer, bridge_gaugefields, to_bridge

include("build.jl")
include("capi.jl")
include("context.jl")
include("fields.jl")
include("gaugefields.jl")

end
