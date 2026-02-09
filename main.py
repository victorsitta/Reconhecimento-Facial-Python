# importando bibliotecas:
import cv2
from deepface import DeepFace
import os
import json


#Isso foi feiteo por último, todos os arquivos que estao dentro do diretorio
arquivos= os.listdir()

for arquivo in arquivos:  #pega nome por nome
    if "jpg" in arquivo:  #se for jpg pega e analisa o arquivo
        
        #1º ler imagem
        imagem= cv2.imread(arquivo)

        #2º passar imagem para a DeepFaze
        resultados = DeepFace.analyze(imagem, actions=("age", "emotion"))


        #3º Ver os resultados da análise
        
        # Extrair informações relevantes
        for resultado in resultados:
            idade = resultado['age']
            confianca_rosto = resultado['face_confidence']
            emocao_dominante = resultado['dominant_emotion']
            emocao_porcentagens = resultado['emotion']
        
            # Exibir os resultados de forma organizada
            print(f"\nArquivo: {arquivo}")
            print(f"Idade Estimada: {idade}")
            print(f"Confiança na Detecção do Rosto: {confianca_rosto * 100:.2f}%")
            print(f"Emoção Dominante: {emocao_dominante}")
            print("Porcentagens das Emoções Detectadas:")
            for emocao, porcentagem in emocao_porcentagens.items():
                print(f"  {emocao.capitalize()}: {porcentagem:.2f}%")
                
            
            # Salvar os resultados em um arquivo JSON
            with open(f"{arquivo}_resultado.json", "w") as json_file:
                json.dump(resultado, json_file, indent=4)