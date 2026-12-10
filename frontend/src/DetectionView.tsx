import { useEffect, useRef } from "react";
export default function DetectionView({
  sample,
  output,
}: {
  sample: any;
  output: any;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let alive = true;
    const image = new Image();
    image.onload = () => {
      if (!alive || !ref.current) return;
      const canvas = ref.current;
      canvas.width = 512;
      canvas.height = 512;
      const c = canvas.getContext("2d")!;
      c.fillStyle = "#050808";
      c.fillRect(0, 0, 512, 512);
      const scale = Math.min(512 / image.width, 512 / image.height);
      const w = image.width * scale,
        h = image.height * scale;
      c.drawImage(image, (512 - w) / 2, (512 - h) / 2, w, h);
      const draw = (boxes: number[][], color: string, predicted: boolean) => {
        boxes.forEach((box, i) => {
          c.strokeStyle = color;
          c.lineWidth = 2;
          const [x1, y1, x2, y2] = box.map((v) => v * 512);
          c.strokeRect(x1, y1, x2 - x1, y2 - y1);
          c.fillStyle = color;
          c.font = "12px sans-serif";
          c.fillText(
            predicted
              ? `Pred ${Number(output.scores[i]).toFixed(2)}`
              : "Reference",
            x1,
            Math.max(12, y1 - 4),
          );
        });
      };
      draw(output.ground_truth_boxes || [], "#a0ddc7", false);
      draw(output.boxes || [], "#e6a8bf", true);
    };
    image.src = sample.image_url;
    return () => {
      alive = false;
    };
  }, [sample, output]);
  return (
    <div className="detection-result">
      <canvas
        ref={ref}
        aria-label="Reference lesion boxes in mint and model detections in rose"
      />
      <p>Mint: reference · Rose: prediction with model score</p>
      <p>
        {output.boxes.length} predicted boxes ·{" "}
        {output.ground_truth_boxes?.length || 0} annotated regions
      </p>
      <p>{output.annotation_provenance}</p>
    </div>
  );
}
