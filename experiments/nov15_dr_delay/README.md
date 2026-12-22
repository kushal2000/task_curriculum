# nov15_dr_delay

Can the keypoint policy learn with delays and noise, alone and on top of the friction and hand DR?

**Outcome: worked.** Every seed learned.

| run | DR | fold rate, seeds 1 / 2 / 3 |
|---|---|---|
| `flat7RW_DR_delay` | proprio and action 0-2 steps late, sheet 0-5, joint noise, PD gains | 99 / 98 / 78 % |
| `flat7RW_fricSysid` | identified hand and frictions, no delay (control) | 89 / 91 / 99 % |
| `flat7RW_DR_delay_friction_sysid` | both | 82 / 87 / 99 % |

About 3050 epochs each. In these runs the sheet's delay came on top of the proprioception's. Since 2026-11-19 the two are independent.
