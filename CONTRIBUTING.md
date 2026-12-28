# PR / 审核约定

1. 从 main 创建主题分支（例如 `feature/tail-clock`），只改自有源代码。
2. 描述一个可归因的假设，固定训练/数据角色、随机种子、阈值与停止线；先完成合成反例测试。
3. 6.2 Astra 初审实现、结构、数据泄漏与实验控制；Neon/独立审阅提出反证与盲点；6.3 Astra MAX 终审证据、独立评估资格与后续决策。失败结果照样保留，禁止重调封存。
4. 使用私有PR，提交源码/合成测试与必要匿名汇总；评审关注真实手感、音乐表现、格式正确与不确定性，不能把工程通过当质量验收。
5. 未经所有者授权，不合并默认模型、公开源仓库或添加外部协作者。禁止把私有实验根目录、密钥、原音频或原谱提交 Git。

```powershell
git switch -c feature/example
# 修改代码
python -B -m unittest discover -s tests -v
git status --short
git diff
git add -- keylab tests
git commit -m "Explain one verified change"
git push -u origin feature/example
```

在 GitHub 页面建立PR并附上测试/审阅说明。不要直接强推 main。
