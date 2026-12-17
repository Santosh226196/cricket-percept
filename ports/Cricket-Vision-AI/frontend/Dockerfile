# ---------------------------------------------------------------------------
# CricketVision AI — Next.js dashboard
#
# Multi-stage so the runtime image carries the built app and its production
# dependencies, not the toolchain and the full node_modules tree.
# ---------------------------------------------------------------------------
FROM node:22-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json* ./
# `npm ci` when a lockfile is present (reproducible); `npm install` otherwise,
# so a fresh clone that has not run npm locally still builds.
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi


FROM node:22-alpine AS builder
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY --from=deps /app/node_modules ./node_modules
COPY . .
# Two different consumers, two different values — see the comment in
# next.config.mjs.
#
# NEXT_PUBLIC_API_URL is baked into the *client* bundle and is resolved by the
# browser (only the job WebSocket uses it; HTTP calls are relative). Empty by
# default so the app falls back to its own origin.
ARG NEXT_PUBLIC_API_URL=""
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
# API_PROXY_URL is where the *Next server* forwards /api. `rewrites()` is
# evaluated during `next build` and frozen into .next/routes-manifest.json, so
# this cannot be supplied at container runtime — it has to be here.
ARG API_PROXY_URL="http://localhost:8000"
ENV API_PROXY_URL=$API_PROXY_URL
RUN npm run build


FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000

# Never run the server as root.
RUN addgroup -g 1001 -S nodejs && adduser -S nextjs -u 1001

COPY --from=builder /app/public ./public
COPY --from=builder /app/.next ./.next
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/package.json ./package.json
COPY --from=builder /app/next.config.mjs ./next.config.mjs

USER nextjs
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD wget -qO- http://localhost:3000/ >/dev/null || exit 1

CMD ["npm", "run", "start"]
