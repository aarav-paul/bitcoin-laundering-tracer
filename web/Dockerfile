FROM node:26-alpine AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN STANDALONE=1 npm run build

FROM node:26-alpine
WORKDIR /web
COPY --from=build /web/.next/standalone ./
COPY --from=build /web/.next/static .next/static
ENV PORT=3010 HOSTNAME=0.0.0.0
USER node
CMD ["node", "server.js"]
