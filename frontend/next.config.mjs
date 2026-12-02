/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // The container build sets NEXT_STANDALONE=1; plain builds (and Windows, which cannot create the symlinks) skip it.
  output: process.env.NEXT_STANDALONE ? "standalone" : undefined,
  // The browser only talks to /api/*; route handlers forward to the backend (C-04, FR-OBS-03).
};
export default nextConfig;
