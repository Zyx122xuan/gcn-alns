# 主测试原始数据存放说明

依据预注册 §5，rows.jsonl（362,634,432 字节）超过单文件 95 MB 上限，因此主测试原始行数据、journal、dispatch、summary 和逐运行 gzip 均不纳入 Git。完整目录保存在仓库外，并有独立备份。

- 主存放目录：C:\Users\Administrator\.codex\visualizations\2026\12\22\01a29d01-1b1a-7692-b1dd-540cd05d5385\formal_execution_main
- 备份目录：C:\Users\Administrator\.codex\visualizations\2026\12\22\01a29d01-1b1a-7692-b1dd-540cd05d5385\formal_execution_main_backup
- 主目录文件总量：478953052 字节
- 文件完整性：对应目录中的 SHA256SUMS
- 运行数量：5805，行数量：40365，崩溃：0，失败：0

分析输出已提交到 results/formal_panel/analysis/。SHA256SUMS 中记录逻辑路径和每个原始文件的 SHA-256。
