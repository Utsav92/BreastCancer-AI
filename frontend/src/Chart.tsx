import { useEffect, useRef } from "react";
export default function Chart({
  data,
  title = "",
  height = 260,
  layout = {},
}: {
  data: any[];
  title?: string;
  height?: number;
  layout?: any;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let alive = true;
    let cleanup: (() => void) | undefined;
    import("plotly.js-dist-min").then(({ default: P }) => {
      if (!alive || !ref.current) return;
      const element = ref.current;
      P.react(
        element,
        data,
        {
          title: { text: title, font: { size: 13 } },
          paper_bgcolor: "transparent",
          plot_bgcolor: "transparent",
          font: { family: "Segoe UI, sans-serif", color: "#a6b5bb", size: 11 },
          colorway: ["#9edbc7", "#d8a6b8", "#91b6dd", "#dfc58d"],
          height,
          margin: { l: 44, r: 20, t: title ? 38 : 15, b: 40 },
          xaxis: { gridcolor: "#263035", zeroline: false },
          yaxis: { gridcolor: "#263035", zeroline: false },
          legend: { orientation: "h", y: -0.22 },
          ...layout,
        },
        { responsive: true, displayModeBar: false },
      );
      const observer = new ResizeObserver(() => P.Plots.resize(element));
      observer.observe(element);
      cleanup = () => {
        observer.disconnect();
        P.purge(element);
      };
    });
    return () => {
      alive = false;
      cleanup?.();
    };
  }, [data, title, height, layout]);
  return (
    <div
      role="img"
      aria-label={title || "Measured experiment chart"}
      ref={ref}
      className="chart"
    />
  );
}
