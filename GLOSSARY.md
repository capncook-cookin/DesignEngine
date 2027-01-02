# DesignEngine

Native realtime node graph engine. This glossary fixes the vocabulary used in code, editor UI, docs, and design discussion.

## Graph and nodes

**Node**:
A single processing unit in a **Network**: it reads input ports, reads parameters, and writes output ports when cooked.
_Avoid_: Operator, op (use only when comparing with TouchDesigner)

**Built-in Node**:
A **Node** whose kind ships compiled into the engine and appears in the editor's Add menu. All shipped nodes are built-in nodes.
_Avoid_: Built-in operator, core op, plugin

**Custom Node**:
A **Node** authored outside the engine and loaded at runtime. Not supported; deferred.
_Avoid_: Plugin, custom operator

**Network**:
The set of **Node**s and wires at one level of a **Document**, including the top level and the inside of a **Component**.

**Component**:
A **Node** that holds a child **Network**. Its ports come from the **Component Input** and **Component Output** boundary nodes inside that network.
_Avoid_: Subnet, COMP, group

**Component Input**, **Component Output**:
Boundary **Node**s inside a **Component** that expose one input port and one output port, respectively, on the parent **Component**.

**Display Node**:
The **Node** flagged to be shown in the editor viewer and Perform Mode. At most one per **Network**; only an output sink node can be flagged.
_Avoid_: Preview flag, viewer flag

## Data values

**Control**:
A scalar, vector, or boolean value carried on a **Control** port; not an image and not **Tracks**.
_Avoid_: Channel, parameter value

**Tracks Channel**:
A built-in **Node** that extracts one coordinate of one **Landmark** from **Tracks** and emits it as a **Control** value.
_Avoid_: CHOP, export, channel operator

## Tracking

**Tracks**:
The structured tracking result produced for one source frame: a list of **Tracked Subject**s plus the source frame id. A port-level value type, separate from image data.
_Avoid_: Landmarks (that is one part of Tracks), skeleton, tracking data

**Tracked Subject**:
One detected entity inside **Tracks** (one hand, one face, one body), carrying its kind, confidence, optional handedness, and **Landmark**s.
_Avoid_: Detection, track, actor

**Landmark**:
One point of a **Tracked Subject**, with a stable index within its subject kind and normalized coordinates (plus visibility/depth where the model provides them).
_Avoid_: Point, keypoint, joint

**Tracking Node**:
A built-in **Node** that runs a user-supplied ONNX model on its input image and outputs **Tracks** plus a preview image. Variants: **Hand Tracking Node**, **Face Tracking Node**, **Pose Tracking Node**.
_Avoid_: Tracker, tracking operator, detector

**Hand**:
One **Tracked Subject** of kind Hand inside **Tracks**: 21 **Landmark**s in MediaPipe hand topology, optional handedness, and confidence. At most two hands per frame.
_Avoid_: Hand track, hand detection

**Palm**:
The hand's two anchor points: the wrist and the palm center (mean of the four finger-base landmarks).
_Avoid_: Hand center, hand root

**Fingertip**:
The outermost **Landmark** of each of the five fingers: thumb, index, middle, ring, pinky. Addressable by name or by its landmark index.
_Avoid_: Finger point, fingertip joint

**Handedness**:
Whether a **Hand** is classified left or right by the model. Advisory only; mirroring the source image swaps the label.
_Avoid_: Hand side, chirality

**Preview Image**:
The image output of a **Tracking Node**: the input frame with landmarks and skeleton drawn on top, for display and debugging.
_Avoid_: Overlay, debug view
