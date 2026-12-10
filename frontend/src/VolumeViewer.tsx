import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Cube } from "@phosphor-icons/react";
type Volume = {
  shape: number[];
  spacing: number[];
  data: number[];
  provenance: string;
};
function Slice({
  volume,
  plane,
  index,
}: {
  volume: Volume;
  plane: number;
  index: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const axes = [0, 1, 2].filter((a) => a !== plane);
    const w = volume.shape[axes[0]],
      h = volume.shape[axes[1]];
    canvas.width = w;
    canvas.height = h;
    const context = canvas.getContext("2d")!;
    const image = context.createImageData(w, h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const pos = [0, 0, 0];
        pos[plane] = index;
        pos[axes[0]] = x;
        pos[axes[1]] = y;
        const value =
          volume.data[
            pos[0] + volume.shape[0] * (pos[1] + volume.shape[1] * pos[2])
          ];
        const offset = 4 * (y * w + x);
        image.data[offset] =
          image.data[offset + 1] =
          image.data[offset + 2] =
            value;
        image.data[offset + 3] = 255;
      }
    context.putImageData(image, 0, 0);
  }, [volume, plane, index]);
  return (
    <canvas
      ref={ref}
      aria-label={
        ["Sagittal", "Coronal", "Axial"][plane] +
        " synthetic geometry fixture slice"
      }
    />
  );
}
function VTKVolume({ volume }: { volume: Volume }) {
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let alive = true;
    let clean: (() => void) | undefined;
    (async () => {
      try {
        await import("@kitware/vtk.js/Rendering/Profiles/Volume");
        const [
          { default: Window },
          { default: ImageData },
          { default: ArrayData },
          { default: Mapper },
          { default: Actor },
          { default: Color },
          { default: Opacity },
        ] = await Promise.all([
          import("@kitware/vtk.js/Rendering/Misc/GenericRenderWindow"),
          import("@kitware/vtk.js/Common/DataModel/ImageData"),
          import("@kitware/vtk.js/Common/Core/DataArray"),
          import("@kitware/vtk.js/Rendering/Core/VolumeMapper"),
          import("@kitware/vtk.js/Rendering/Core/Volume"),
          import("@kitware/vtk.js/Rendering/Core/ColorTransferFunction"),
          import("@kitware/vtk.js/Common/DataModel/PiecewiseFunction"),
        ]);
        if (!alive || !ref.current) return;
        const window = Window.newInstance({ background: [0.025, 0.04, 0.045] });
        window.setContainer(ref.current);
        const image = ImageData.newInstance();
        image.setDimensions(volume.shape as [number, number, number]);
        image.setSpacing(volume.spacing as [number, number, number]);
        image
          .getPointData()
          .setScalars(
            ArrayData.newInstance({
              name: "Synthetic test intensities",
              values: Uint8Array.from(volume.data),
            }),
          );
        const mapper = Mapper.newInstance();
        mapper.setInputData(image);
        mapper.setSampleDistance(0.8);
        const actor = Actor.newInstance();
        actor.setMapper(mapper);
        const color = Color.newInstance();
        color.addRGBPoint(0, 0.03, 0.06, 0.06);
        color.addRGBPoint(80, 0.28, 0.48, 0.44);
        color.addRGBPoint(160, 0.62, 0.86, 0.77);
        color.addRGBPoint(255, 0.95, 0.91, 0.79);
        const opacity = Opacity.newInstance();
        opacity.addPoint(0, 0);
        opacity.addPoint(65, 0);
        opacity.addPoint(100, 0.025);
        opacity.addPoint(160, 0.13);
        opacity.addPoint(255, 0.6);
        actor.getProperty().setRGBTransferFunction(0, color);
        actor.getProperty().setScalarOpacity(0, opacity);
        actor.getProperty().setInterpolationTypeToLinear();
        window.getRenderer().addVolume(actor);
        window.getRenderer().resetCamera();
        window.resize();
        window.getRenderWindow().render();
        const observer = new ResizeObserver(() => window.resize());
        observer.observe(ref.current);
        clean = () => {
          observer.disconnect();
          window.delete();
          actor.delete();
          mapper.delete();
          image.delete();
          color.delete();
          opacity.delete();
        };
      } catch (e) {
        if (alive) setError("Volume rendering unavailable: " + String(e));
      }
    })();
    return () => {
      alive = false;
      clean?.();
    };
  }, [volume]);
  return (
    <div className="vtk-stage">
      {error ? (
        <p role="alert" className="prose">
          {error}. Orthogonal slices remain available.
        </p>
      ) : (
        <div
          ref={ref}
          aria-label="Interactive VTK synthetic volume. Drag to rotate and scroll to zoom."
        />
      )}
    </div>
  );
}
export default function VolumeViewer() {
  const [volume, setVolume] = useState<Volume | null>(null);
  const [sources, setSources] = useState<any[]>([]);
  const [selected, setSelected] = useState("fixture");
  const [error, setError] = useState("");
  const [slices, setSlices] = useState([32, 32, 32]);
  const [show3d, set3d] = useState(false);
  useEffect(() => {
    api<any[]>("research-volumes")
      .then(setSources)
      .catch((e) => setError(String(e)));
  }, []);
  useEffect(() => {
    setError("");
    setVolume(null);
    api<Volume>(
      selected === "fixture"
        ? "volume-fixture"
        : "research-volumes/" + encodeURIComponent(selected),
    )
      .then((v) => {
        setVolume(v);
        setSlices(v.shape.map((n) => Math.floor(n / 2)));
      })
      .catch((e) => setError(String(e)));
  }, [selected]);
  if (error)
    return (
      <p role="alert" className="error">
        {error}
      </p>
    );
  if (!volume)
    return <p className="loading">Loading synthetic geometry fixture…</p>;
  return (
    <div className="volume-lab">
      <div className="volume-controls">
        <label>
          Volume source
          <select
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
          >
            <option value="fixture">SYNTHETIC geometry fixture</option>
            {sources.map((s) => (
              <option key={s.sample_id} value={s.sample_id}>
                {s.source} / {s.sample_id}
              </option>
            ))}
          </select>
        </label>
        {["Sagittal", "Coronal", "Axial"].map((name, plane) => (
          <label key={name}>
            {name} slice · {slices[plane]}
            <input
              type="range"
              min={0}
              max={volume.shape[plane] - 1}
              value={slices[plane]}
              onChange={(e) =>
                setSlices((s) =>
                  s.map((v, i) => (i === plane ? +e.target.value : v)),
                )
              }
            />
          </label>
        ))}
        <button className="button secondary" onClick={() => set3d(!show3d)}>
          <Cube size={17} />
          {show3d ? "Hide 3D fixture" : "Render 3D fixture"}
        </button>
      </div>
      <div className="volume-views">
        {["Sagittal", "Coronal", "Axial"].map((name, i) => (
          <div className="volume-plane" key={name}>
            <h3>{name}</h3>
            <Slice volume={volume} plane={i} index={slices[i]} />
          </div>
        ))}
      </div>
      {show3d && <VTKVolume volume={volume} />}
      <p className="volume-note">
        {volume.provenance}{" "}
        {selected === "fixture"
          ? "This mathematical volume tests slice indexing and rendering. It contains no patient data or medical evidence."
          : "Only approved public research volumes are available. Geometry requires source metadata review."}{" "}
        No tumour surface is inferred.
      </p>
    </div>
  );
}
