# Production Incident Runbook

## Severity Levels

- SEV1: Complete outage or data loss affecting all customers. Page the on-call engineer immediately; response within 15 minutes.
- SEV2: Major feature degraded for many customers. Response within 30 minutes.
- SEV3: Minor issue with a workaround. Handle during business hours.

## Error Code E-4012

Error E-4012 means the payment gateway token has expired. Rotate the token with
`payctl rotate --env prod` and restart the billing-worker deployment. If the error persists for more than
10 minutes, escalate to the Payments team in #payments-oncall.

## Postmortems

Every SEV1 and SEV2 incident requires a blameless postmortem within 5 business days, published in Confluence
under Engineering > Postmortems. Action items are tracked in Jira with the label `postmortem`.
