/** @type {import('next').NextConfig} */

/**
 * Where the *Next server* forwards `/api` to.
 *
 * This is deliberately not a `NEXT_PUBLIC_` variable. Two different machines
 * resolve this URL and they do not agree:
 *
 * - the Next server proxies to it, so in a compose stack it must be the
 *   service name, `http://api:8000`;
 * - the browser resolves `NEXT_PUBLIC_API_URL` (for the job WebSocket), and
 *   cannot resolve a compose service name at all.
 *
 * Using one variable for both made the dockerised dashboard proxy to
 * `localhost:8000` *inside the frontend container*, where nothing listens, so
 * every API call returned 500 while all three containers reported healthy.
 *
 * Note that `rewrites()` is evaluated by `next build` and frozen into
 * `.next/routes-manifest.json` — setting this at container runtime has no
 * effect, so it has to be a build argument.
 */
const API_URL =
  process.env.API_PROXY_URL || process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const nextConfig = {
  reactStrictMode: true,
  // Proxy API calls through Next in development so the browser sees one
  // origin: no CORS preflight, and relative URLs work in both dev and Docker.
  async rewrites() {
    return [
      { source: "/api/:path*", destination: `${API_URL}/api/:path*` },
      { source: "/static/:path*", destination: `${API_URL}/static/:path*` },
    ];
  },
};

export default nextConfig;
