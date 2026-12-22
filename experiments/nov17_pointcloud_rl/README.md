# nov17_pointcloud_rl

SAPG with the point-cloud student as the actor: from scratch, or finetuned from a DAgger student.

**Outcome: finetuning worked, training from scratch failed.** Later point-cloud runs therefore start from a trained student.

| runs | start | fold rate |
|---|---|---|
| `M2_B-noise` / `M2_B-noise-nodelay` | scratch | 11 / 26 % |
| `M2_A-noise` / `M2_A-noise-nodelay` | scratch | 1 / 1 % |
| `M3px_B-noise` / `M3mix_B-noise` / `M3vbd_B-noise` | DAgger student | 96 / 93 / 81 % |
| `M3px_A-noise` / `M3vbd_A-noise` | DAgger student | 81 / 45 % |

- A = no goal cloud, B = with goal cloud. One seed; scratch 3050 epochs, finetunes 1000.
- A finetune needs a learning rate of 8.8e-6: 1e-4 wipes the policy in one update.
