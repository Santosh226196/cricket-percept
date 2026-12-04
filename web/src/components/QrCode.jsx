import { useMemo } from "react";
import qrcode from "qrcode-generator";

/** Offline QR renderer (no QR image service, no cloud request). */
export default function QrCode({ value = "", size = 140, label = "QR code" }) {
  const model = useMemo(() => {
    if (!value) return null;
    try {
      const qr = qrcode(0, "M");
      qr.addData(value);
      qr.make();
      return qr;
    } catch {
      return null;
    }
  }, [value]);

  if (!model) return <div className="qr-placeholder" style={{ width: size, height: size }}>Preparing QR…</div>;
  const count = model.getModuleCount();
  const quiet = 4;
  const total = count + quiet * 2;
  const cells = [];
  for (let row = 0; row < count; row++) {
    for (let col = 0; col < count; col++) {
      if (model.isDark(row, col)) {
        cells.push(<rect key={`${row}-${col}`} x={col + quiet} y={row + quiet} width="1" height="1" />);
      }
    }
  }
  return (
    <svg className="qr-code" width={size} height={size} viewBox={`0 0 ${total} ${total}`}
      role="img" aria-label={label} shapeRendering="crispEdges">
      <rect width={total} height={total} fill="#fff" />
      <g fill="#07140e">{cells}</g>
    </svg>
  );
}
