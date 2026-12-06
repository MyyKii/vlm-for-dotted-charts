# Simplify transforms, scoring, and tracking

Image transforms skip RGB conversion, cropping, and resizing when the image
already meets the requested conditions. The identity transform still returns
an independent image. The run entry points check output paths before loading
the dataset. Run metadata builds cohort counts in one pass, and the error
overlay writer consumes validated prediction status from the evaluator.

MLflow selects parameter fields once and retains one synchronous scalar
batch. The focused adapter, experiment, metric, and review tests reported
40 passes with the existing MLflow SQLAlchemy warning. Tests cover raster
parity, output-check ordering, invalid predictions, overlay limits, and
local MLflow success and failure.
