# Run without arguments for standard Field_G storage. To include a native
# round trip, pass the path to libbridge_c.so as the only argument.
import JACC
JACC.@init_backend
using Gaugefields

dims = (4, 4, 4, 8)
U = gauge_configuration(dims; start=:hot, seed=17)
B = to_bridge(U)
raw = bridge_buffer(B)
@assert size(raw) == (3, 3, dims..., 4)
@assert B[1][1, 2, 1, 1, 1, 1] == raw[2, 1, 1, 1, 1, 1, 1]

# Reuse a standard buffer and copy back into the original backend.
buffer = gauge_configuration(dims; backend=BridgeBackend())
copy_configuration!(buffer, U)
@assert bridge_buffer(buffer) == raw
V = similar.(U)
copy_configuration!(V, B)
@assert bridge_buffer(to_bridge(V)) == raw

if !isempty(ARGS)
    ctx = BridgeContext(only(ARGS), U)
    to_bridge_native(B, ctx) do native
        restored = to_bridge(native)
        @assert bridge_buffer(restored) == raw
    end
    close(ctx)
end
