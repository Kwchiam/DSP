
FROM cubejs/cube:latest

USER root

# Install the newer MSSQL driver inside Cube's own driver directory
RUN npm install \
    --prefix /cube/node_modules/@cubejs-backend/mssql-driver \
    --no-save \
    --package-lock=false \
    --legacy-peer-deps \
    mssql@12.7.0
