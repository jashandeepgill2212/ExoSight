import { ImageResponse } from "next/og";

export const alt =
  "ExoSight — Independent NASA Kepler DR25 exoplanet transit-screening platform";
export const size = {
  width: 1200,
  height: 630,
};
export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "row",
          alignItems: "center",
          justifyContent: "space-between",
          background:
            "linear-gradient(135deg, #02050c 0%, #071329 52%, #0c1f3f 100%)",
          padding: "72px 84px",
          fontFamily: "sans-serif",
          color: "#f8fafc",
        }}
      >
        {/* Left text column */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            maxWidth: "690px",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              marginBottom: "28px",
            }}
          >
            <div
              style={{
                display: "flex",
                width: "10px",
                height: "10px",
                borderRadius: "9999px",
                background: "#38bdf8",
                marginRight: "14px",
              }}
            />
            <span
              style={{
                fontSize: "20px",
                fontWeight: 600,
                letterSpacing: "4px",
                color: "#7dd3fc",
                textTransform: "uppercase",
              }}
            >
              Transit Intelligence
            </span>
          </div>

          <div
            style={{
              display: "flex",
              fontSize: "88px",
              fontWeight: 700,
              letterSpacing: "-2px",
              lineHeight: 1.02,
              color: "#ffffff",
              marginBottom: "26px",
            }}
          >
            ExoSight
          </div>

          <div
            style={{
              display: "flex",
              fontSize: "30px",
              fontWeight: 600,
              lineHeight: 1.3,
              color: "#e2e8f0",
              marginBottom: "18px",
            }}
          >
            NASA Kepler DR25 Transit-Screening Platform
          </div>

          <div
            style={{
              display: "flex",
              fontSize: "22px",
              fontWeight: 400,
              lineHeight: 1.4,
              color: "#94a3b8",
            }}
          >
            Deep learning for exoplanet transit screening
          </div>

          <div
            style={{
              display: "flex",
              marginTop: "42px",
              fontSize: "17px",
              letterSpacing: "0.5px",
              color: "#64748b",
            }}
          >
            exo-sight-mu.vercel.app
          </div>
        </div>

        {/* Right orbital visual (pure inline SVG, zero external assets) */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            width: "340px",
            height: "340px",
          }}
        >
          <svg
            width="340"
            height="340"
            viewBox="0 0 340 340"
            xmlns="http://www.w3.org/2000/svg"
          >
            <circle
              cx="170"
              cy="170"
              r="146"
              fill="#0a1f3d"
              fillOpacity="0.45"
              stroke="#38bdf8"
              strokeOpacity="0.22"
              strokeWidth="1.5"
            />
            <ellipse
              cx="170"
              cy="170"
              rx="148"
              ry="58"
              transform="rotate(-24 170 170)"
              fill="none"
              stroke="#38bdf8"
              strokeOpacity="0.82"
              strokeWidth="4"
            />
            <ellipse
              cx="170"
              cy="170"
              rx="124"
              ry="44"
              transform="rotate(-24 170 170)"
              fill="none"
              stroke="#818cf8"
              strokeOpacity="0.42"
              strokeWidth="2"
            />
            <circle
              cx="170"
              cy="170"
              r="68"
              fill="#0e2a50"
              stroke="#7dd3fc"
              strokeWidth="3.5"
            />
            <circle cx="148" cy="148" r="22" fill="#38bdf8" fillOpacity="0.22" />
            <circle cx="292" cy="116" r="14" fill="#38bdf8" />
            <circle cx="62" cy="218" r="6" fill="#7dd3fc" fillOpacity="0.7" />
          </svg>
        </div>
      </div>
    ),
    {
      ...size,
    }
  );
}
