"""
Crea report HTML per verificare visivamente le letture OCR
"""
import pandas as pd
import base64
from pathlib import Path

# Percorsi
RESULTS_CSV = r"C:\Users\scugl\Desktop\anpr_system (1)\risultati\results.csv"
RESULTS_DIR = Path(r"C:\Users\scugl\Desktop\anpr_system (1)\risultati")
OUTPUT_HTML = RESULTS_DIR / "verification_report.html"

def img_to_base64(img_path):
    """Converte immagine in base64 per embedding HTML"""
    try:
        with open(img_path, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    except:
        return None

def create_html_report():
    print("📊 Creazione report di verifica OCR...")
    
    # Carica CSV
    df = pd.read_csv(RESULTS_CSV)
    df['confidence_ocr'] = df['confidence_ocr'].astype(float)
    
    # Ordina per confidence (peggiori prima)
    df = df.sort_values('confidence_ocr')
    
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>ANPR OCR Verification Report</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: #1e1e1e;
                color: #d4d4d4;
                margin: 0;
                padding: 20px;
            }
            .header {
                background: #2d2d30;
                padding: 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.3);
            }
            .stats {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin-top: 15px;
            }
            .stat-box {
                background: #3e3e42;
                padding: 15px;
                border-radius: 6px;
                text-align: center;
            }
            .stat-value {
                font-size: 32px;
                font-weight: bold;
                color: #4ec9b0;
            }
            .stat-label {
                font-size: 14px;
                color: #9cdcfe;
                margin-top: 5px;
            }
            .entry {
                background: #2d2d30;
                margin-bottom: 20px;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 2px 4px rgba(0,0,0,0.3);
                border-left: 4px solid #007acc;
            }
            .entry.bad {
                border-left-color: #f48771;
            }
            .entry.medium {
                border-left-color: #dcdcaa;
            }
            .entry.good {
                border-left-color: #4ec9b0;
            }
            .entry-header {
                background: #3e3e42;
                padding: 15px 20px;
                display: grid;
                grid-template-columns: 1fr auto auto;
                gap: 20px;
                align-items: center;
            }
            .entry-title {
                font-size: 14px;
                color: #9cdcfe;
                word-break: break-all;
            }
            .ocr-text {
                font-size: 24px;
                font-weight: bold;
                font-family: 'Courier New', monospace;
                color: #4ec9b0;
                background: #1e1e1e;
                padding: 8px 16px;
                border-radius: 4px;
            }
            .confidence {
                text-align: right;
            }
            .conf-value {
                font-size: 18px;
                font-weight: bold;
            }
            .conf-label {
                font-size: 12px;
                color: #858585;
            }
            .entry-body {
                padding: 20px;
                text-align: center;
            }
            .entry-body img {
                max-width: 100%;
                height: auto;
                border-radius: 4px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.4);
            }
            .verification {
                margin-top: 15px;
                display: flex;
                gap: 10px;
                justify-content: center;
            }
            .verify-btn {
                padding: 10px 20px;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                font-size: 14px;
                font-weight: bold;
                transition: all 0.3s;
            }
            .verify-btn.correct {
                background: #4ec9b0;
                color: #1e1e1e;
            }
            .verify-btn.wrong {
                background: #f48771;
                color: #1e1e1e;
            }
            .verify-btn:hover {
                transform: scale(1.05);
                box-shadow: 0 4px 8px rgba(0,0,0,0.3);
            }
            .filter-bar {
                background: #2d2d30;
                padding: 15px 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                display: flex;
                gap: 15px;
                align-items: center;
            }
            .filter-btn {
                padding: 8px 16px;
                background: #3e3e42;
                border: 2px solid #007acc;
                border-radius: 4px;
                color: #9cdcfe;
                cursor: pointer;
                transition: all 0.3s;
            }
            .filter-btn:hover, .filter-btn.active {
                background: #007acc;
                color: white;
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🚗 ANPR OCR Verification Report</h1>
            <p>Verifica manuale delle letture OCR per identificare errori e pattern</p>
            <div class="stats">
                <div class="stat-box">
                    <div class="stat-value">""" + str(len(df)) + """</div>
                    <div class="stat-label">Targhe Totali</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">""" + str(len(df[df['confidence_ocr'] > -1.0])) + """</div>
                    <div class="stat-label">Alta Confidence</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">""" + str(len(df[(df['confidence_ocr'] > -3.0) & (df['confidence_ocr'] <= -1.0)])) + """</div>
                    <div class="stat-label">Media Confidence</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">""" + str(len(df[df['confidence_ocr'] <= -3.0])) + """</div>
                    <div class="stat-label">Bassa Confidence</div>
                </div>
            </div>
        </div>
        
        <div class="filter-bar">
            <span style="color: #9cdcfe; font-weight: bold;">Filtra:</span>
            <button class="filter-btn active" onclick="filterEntries('all')">Tutte</button>
            <button class="filter-btn" onclick="filterEntries('bad')">Bassa Conf</button>
            <button class="filter-btn" onclick="filterEntries('medium')">Media Conf</button>
            <button class="filter-btn" onclick="filterEntries('good')">Alta Conf</button>
        </div>
        
        <div id="entries">
    """
    
    # Genera entries
    for idx, row in df.iterrows():
        file_base = Path(row['file']).stem
        plate_num = row.get('plate_num', 1)
        img_pattern = f"annotated_{file_base}_plate{plate_num}.jpg"
        img_path = RESULTS_DIR / img_pattern
        
        conf = row['confidence_ocr']
        if conf > -1.0:
            category = 'good'
            color = '#4ec9b0'
        elif conf > -3.0:
            category = 'medium'
            color = '#dcdcaa'
        else:
            category = 'bad'
            color = '#f48771'
        
        html += f"""
        <div class="entry {category}" data-category="{category}">
            <div class="entry-header">
                <div class="entry-title">{row['file']}</div>
                <div class="ocr-text">{row['text']}</div>
                <div class="confidence">
                    <div class="conf-value" style="color: {color};">{conf:.2f}</div>
                    <div class="conf-label">OCR Confidence</div>
                </div>
            </div>
            <div class="entry-body">
        """
        
        if img_path.exists():
            img_b64 = img_to_base64(img_path)
            if img_b64:
                html += f'<img src="data:image/jpeg;base64,{img_b64}" alt="Annotated plate">'
            else:
                html += '<p style="color: #f48771;">❌ Errore caricamento immagine</p>'
        else:
            html += f'<p style="color: #f48771;">❌ Immagine non trovata: {img_pattern}</p>'
        
        html += """
                <div class="verification">
                    <button class="verify-btn correct" onclick="markCorrect(this)">✓ Corretta</button>
                    <button class="verify-btn wrong" onclick="markWrong(this)">✗ Errata</button>
                </div>
            </div>
        </div>
        """
    
    html += """
        </div>
        
        <script>
            let stats = {correct: 0, wrong: 0, total: """ + str(len(df)) + """};
            
            function markCorrect(btn) {
                const entry = btn.closest('.entry');
                entry.style.opacity = '0.5';
                btn.style.background = '#6fc96f';
                btn.textContent = '✓ VERIFICATA';
                btn.disabled = true;
                btn.nextElementSibling.disabled = true;
                stats.correct++;
                updateStats();
            }
            
            function markWrong(btn) {
                const entry = btn.closest('.entry');
                entry.style.opacity = '0.5';
                btn.style.background = '#ff6b6b';
                btn.textContent = '✗ ERRATA';
                btn.disabled = true;
                btn.previousElementSibling.disabled = true;
                stats.wrong++;
                updateStats();
            }
            
            function updateStats() {
                console.log('Corrette:', stats.correct, 'Errate:', stats.wrong, 'Rimanenti:', stats.total - stats.correct - stats.wrong);
            }
            
            function filterEntries(category) {
                const entries = document.querySelectorAll('.entry');
                const buttons = document.querySelectorAll('.filter-btn');
                
                buttons.forEach(btn => btn.classList.remove('active'));
                event.target.classList.add('active');
                
                entries.forEach(entry => {
                    if (category === 'all' || entry.dataset.category === category) {
                        entry.style.display = 'block';
                    } else {
                        entry.style.display = 'none';
                    }
                });
            }
        </script>
    </body>
    </html>
    """
    
    # Salva HTML
    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"✅ Report HTML creato: {OUTPUT_HTML}")
    print(f"📊 {len(df)} targhe nel report")
    print(f"\n🌐 Apri il file nel browser per verificare le letture OCR")
    
    return OUTPUT_HTML

if __name__ == '__main__':
    html_path = create_html_report()
    
    # Apri automaticamente nel browser
    import webbrowser
    webbrowser.open(str(html_path))
    print(f"\n🚀 Report aperto nel browser predefinito")
