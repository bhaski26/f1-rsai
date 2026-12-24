import { createPublicHistoricalHandler } from "../../server/publicHistorical.mjs";

export default { fetch: createPublicHistoricalHandler("catalog") };
