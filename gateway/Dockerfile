FROM node:20-alpine

WORKDIR /app

# 先複製依賴清單，利用 Docker layer cache
COPY package*.json ./
RUN npm ci --omit=dev
# 再複製程式碼
COPY src ./src
COPY .env.example ./.env.example
ENV NODE_ENV=production \
    GATEWAY_PORT=8000
EXPOSE 8000
CMD ["npm", "run", "start"]