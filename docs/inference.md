# Inference plan

The ASP.NET Core backend will send authorized input to the private FastAPI service. The service will validate the approved input, preprocess imagery for YOLO11, run inference, and map model outputs to the approved result format. Post-flight video frame extraction belongs to the agreed workflow. Confirm which component owns extraction before implementation.

Confirm input formats, image dimensions, preprocessing, class mapping, bounding box conventions, and confidence interpretation. Define behavior for invalid inputs, empty detections, and inference failures in the approved contract.

Treat predictions as candidates for human verification. Preserve source and GPS provenance through the approved contract. Confirm where GPS is extracted and associated with evidence before implementing that path.
