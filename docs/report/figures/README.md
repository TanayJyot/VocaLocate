# Report figures

Figures 1 and 2 of the final report, drawn in the style of the CSC490 lecture diagrams.

| Figure | File | Modelled on |
| --- | --- | --- |
| 1 · System design, online and offline | `fig1_system_design.png` | Week 12 "System Design for Recommendations and Search": online stages with model and index cylinders, numbered steps, offline work under each stage it feeds, and dashed arrows for the artifacts that cross over. The medallion pipeline follows the Week 10 slide. |
| 2 · AWS infrastructure (prod) | `fig2_aws_infrastructure.png` | Week 3 "Infrastructure Diagram": a dashed region, a solid VPC with a tinted public subnet, service tiles, and a VPC endpoint. |

The sources are hand-written HTML in `src/` (`common.js` draws the arrows). To re-render at 3x scale with Playwright and Chrome:

```bash
python src/render.py src/fig1.html fig1_system_design.png 3
python src/render.py src/fig2.html fig2_aws_infrastructure.png 3
```

Every value in the figures was checked against the code and the Terraform in `infra/`:

- Fargate task size (4 vCPU, 16 GB);
- Step Functions states;
- S3 gateway endpoint, no NAT gateway;
- replication to the us-east-2 backup stack;
- promotion threshold (MRR 0.273 on QVIM DEV);
- 256-clip indexing chunks;
- the 8 s LLM timeout.
