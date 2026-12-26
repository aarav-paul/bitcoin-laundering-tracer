import type { NextConfig } from "next";

const config: NextConfig = {
  turbopack: { root: import.meta.dirname },
  output: process.env.STANDALONE ? "standalone" : undefined, // set by the Dockerfile
};
export default config;
