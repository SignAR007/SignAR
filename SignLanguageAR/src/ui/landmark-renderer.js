/* Shared hand-only camera overlay for collector and interpreter results. */
(() => {
  "use strict";
  const PIPELINE = window.SignARPipeline;
  const HAND_CONNECTIONS = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [0, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [5, 9],
    [9, 10],
    [10, 11],
    [11, 12],
    [9, 13],
    [13, 14],
    [14, 15],
    [15, 16],
    [13, 17],
    [17, 18],
    [18, 19],
    [19, 20],
    [0, 17],
  ];
  const isDrawable = (point) => PIPELINE.isVisiblePoint(point);

  function drawConnections(context, points, mapPoint, color, lineWidth) {
    context.save();
    context.strokeStyle = color;
    context.lineWidth = lineWidth;
    context.lineCap = "round";
    context.lineJoin = "round";
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = points[start],
        b = points[end];
      if (!isDrawable(a) || !isDrawable(b)) continue;
      const pa = mapPoint(a),
        pb = mapPoint(b);
      context.beginPath();
      context.moveTo(pa.x, pa.y);
      context.lineTo(pb.x, pb.y);
      context.stroke();
    }
    context.restore();
  }

  function drawPoints(context, points, mapPoint, radius, color) {
    context.save();
    context.fillStyle = color;
    for (const point of points) {
      if (!isDrawable(point)) continue;
      const position = mapPoint(point);
      context.beginPath();
      context.arc(position.x, position.y, radius, 0, Math.PI * 2);
      context.fill();
    }
    context.restore();
  }

  function draw(
    canvas,
    results,
    sourceWidth,
    sourceHeight,
    viewportWidth,
    viewportHeight,
    trackingState,
  ) {
    if (
      !canvas ||
      !results ||
      sourceWidth <= 0 ||
      sourceHeight <= 0 ||
      !viewportWidth ||
      !viewportHeight
    )
      return;
    const { width, height } = PIPELINE.trackingFrameSize(
      sourceWidth,
      sourceHeight,
      trackingState,
    );
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, width, height);
    const scale = Math.max(
      viewportWidth / sourceWidth,
      viewportHeight / sourceHeight,
    );
    const offsetX = (viewportWidth - sourceWidth * scale) / 2;
    const offsetY = (viewportHeight - sourceHeight * scale) / 2;
    const mapPoint = (point) => ({
      x: ((point.x * sourceWidth * scale + offsetX) * width) / viewportWidth,
      y: ((point.y * sourceHeight * scale + offsetY) * height) / viewportHeight,
    });
    const left = results.leftHandLandmarks || [],
      right = results.rightHandLandmarks || [];
    const lineWidth = (weight) => Math.max(1.3, (width / 600) * weight),
      radius = Math.max(1.3, width / 850);
    drawConnections(context, left, mapPoint, "#b8a3ff", lineWidth(2.7));
    drawPoints(context, left, mapPoint, radius, "#e0d8ff");
    drawConnections(context, right, mapPoint, "#43dfad", lineWidth(2.7));
    drawPoints(context, right, mapPoint, radius, "#a7f3d0");
  }

  window.SignARLandmarkRenderer = Object.freeze({ draw });
})();
