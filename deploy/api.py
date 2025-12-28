from methods import deploy
from flask import Flask, request, jsonify
import json

app = Flask(__name__)
d={
    'Positive':"Satisfied",
    "Neutral":"Satisfied",
    "Negative":"Not Satisfied"
}
@app.route('/uploader', methods = ['GET', 'POST'])
def upload_file():
    
    if request.method == 'POST':
        f = request.files['file']
        f.save('deploy\\files\\'+f.filename)
       
        print('files\\'+f.filename)
        results = deploy('deploy\\files\\'+f.filename) 
        return jsonify(
            {
                'prediction':results,
                'result':d[results]
            })

if __name__ == "__main__":
    app.run(host='0.0.0.0',port=5000,debug=True)

