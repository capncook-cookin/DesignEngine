# Control data flows only over typed wires, not parameter bindings

Tracking results and control values reach other nodes through typed ports (`Tracks`, `Control`), never by binding a node parameter to an external source as TouchDesigner exports (CHOP) do. Parameter bindings create hidden dependencies the runtime cache/invalidation does not see; wire-only keeps the typed-port model, dependency tracking, and tests simple. Revisit only if real workflows need one value fanned into many parameters without extra nodes.
