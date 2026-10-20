# Decision Policy

The rules-only baseline and later investigator crew use the following policy.

- Score at or above the validation-selected high-risk threshold: `ESCALATE`.
- Insufficient prior account history: `ESCALATE`.
- In the gray zone, defined as score at or above half of the high-risk threshold: `ESCALATE` when at least two signals are present among amount $z$-score magnitude of at least 2, three or more prior transactions in one hour, new device, new email domain, or new address.
- Otherwise: `CLEAR`.

The reviewer may retain an investigator decision or change `CLEAR` to `ESCALATE`. It may never change `ESCALATE` to `CLEAR`.