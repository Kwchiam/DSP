
const MSSqlDriver = require('@cubejs-backend/mssql-driver');

module.exports = {
  driverFactory: () =>
    new MSSqlDriver({
      server: process.env.CUBEJS_DB_HOST,
      database: process.env.CUBEJS_DB_NAME,
      port: Number(process.env.CUBEJS_DB_PORT || 1433),
      user: process.env.CUBEJS_DB_USER,
      password: process.env.CUBEJS_DB_PASS,

      options: {
        encrypt: true,
        trustServerCertificate: false,
        useUTC: true,
      },

      authentication: {
        type: 'azure-active-directory-service-principal-secret',
        options: {
          clientId: process.env.CUBEJS_DB_USER,
          clientSecret: process.env.CUBEJS_DB_PASS,
          tenantId: process.env.CUBEJS_DB_AZURE_TENANT_ID,
        },
      },

      requestTimeout: 60000,
      connectionTimeout: 60000,
    }),
};
