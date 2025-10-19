from flask import Flask, render_template_string

app = Flask(__name__)

@app.route('/')
def index():
    # 使用render_template_string直接在这里定义HTML模板
    return render_template_string('''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>同步展示页面</title>
    <script>
    function triggerSubmit() {
        // 注意：这里的JavaScript代码在大多数现实情况下无法跨域操作iframe中的内容
        // 这里只是一个概念性示例
        const iframes = document.querySelectorAll('iframe');
        iframes.forEach(iframe => {
            try {
                // 尝试触发iframe内的按钮点击事件
                const submitButton = iframe.contentWindow.document.querySelector('button#component-6');
                if(submitButton) submitButton.click();
            } catch(e) {
                console.error("无法触发iframe中的按钮，可能由于跨域策略限制。", e);
            }
        });
    }
    </script>
</head>
<body>
    <h1>页面A</h1>
    <iframe src="http://192.168.1.102:7860/" width="100%" height="500px"></iframe>
    <h1>页面B</h1>
    <iframe src="http://192.168.1.119:7860/" width="100%" height="500px"></iframe>
    <br>
    <button onclick="triggerSubmit()">同步触发Submit按钮</button>
</body>
</html>
    ''')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port='6006', debug=True)
