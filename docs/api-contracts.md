# API contract coordination

The ASP.NET Core backend is the planned consumer of the private FastAPI service. Coordinate contract changes with the backend team and record approvals in the [AeroGuard project repository](https://github.com/AeroGuardTIC/aeroguard-project).

Before implementation, agree on input transport, access controls, request correlation, model and schema versions, prediction fields and coordinate conventions, empty results, errors, and timeout and retry behavior. Confirm which GPS and evidence references belong in the service contract.

Use synthetic contract examples. Obtain approval for routes, schemas, and compatibility rules before treating them as implementation requirements.
