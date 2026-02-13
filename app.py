from flask import Flask, render_template, request
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import os 

app = Flask(__name__)

np.random.seed(42)

notas = np.random.uniform(0, 10, 200)
frequencias = np.random.uniform(30, 100, 200)

dados = list(zip(notas, frequencias))
resultado = []

for n, f in dados:
    if n >= 6 and f >= 75:
        resultado.append(1)
    else:
        resultado.append(0)

X_treino, X_teste, y_treino, y_teste = train_test_split(
    dados, resultado, test_size=0.3, random_state=42
)

modelo = DecisionTreeClassifier(max_depth=4)
modelo.fit(X_treino, y_treino)

previsoes = modelo.predict(X_teste)
precisao = accuracy_score(y_teste, previsoes)


def gerar_arvore():
    if not os.path.exists("static"):
        os.makedirs("static")

    plt.figure(figsize=(12, 8))
    plot_tree(
        modelo,
        feature_names=["Nota", "Frequência"],
        class_names=["Reprovado", "Aprovado"],
        filled=True
    )
    plt.savefig("static/arvore.png")
    plt.close()


# 🔥 chama a função FORA dela
gerar_arvore()


@app.route("/", methods=["GET", "POST"])
def home():
    previsao = None
    explicacao = None

    if request.method == "POST":
        nota = float(request.form["nota"])
        frequencia = float(request.form["frequencia"])

        resultado_previsao = modelo.predict([[nota, frequencia]])

        if resultado_previsao[0] == 1:
            previsao = "✅ Aprovado"
        else:
            previsao = "❌ Reprovado"

        explicacao = f"A IA analisou que a nota ({nota}) e a frequência ({frequencia}%) se encaixam nos padrões aprendidos durante o treinamento."

    return render_template(
        "index.html",
        previsao=previsao,
        precisao=round(precisao * 100, 2),
        explicacao=explicacao
    )


if __name__ == "__main__":
    app.run(debug=True)
