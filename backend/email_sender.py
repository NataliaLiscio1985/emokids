import smtplib
import logging
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email.mime.image import MIMEImage
from email import encoders
from typing import List, Dict, Optional
from datetime import datetime
import numpy as np
import smtplib

class EmailSender:
    """
    Envío de correos con adjuntos y cuerpo HTML profesional.
    Compatible con Gmail (STARTTLS). El logo es opcional.
    """

    def __init__(
        self,
        smtp_server: str = "smtp.gmail.com",
        smtp_port: int = 587,
        sender_email: Optional[str] = None,
        sender_password: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.sender_email = sender_email
        self.sender_password = sender_password

        self.logger = logger or logging.getLogger("EmailSender")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    # --------------------------------------------------
    # 1️⃣ Composición del cuerpo HTML
    # --------------------------------------------------
    def _compose_html(self, info_personal=None, datos_analisis=None) -> str:
        info = info_personal or {}
        datos = datos_analisis or {}

        nombre = info.get("nombre", "Participante")
        edad = info.get("edad", "—")
        rol = info.get("rol", "—")
        contexto = info.get("contexto", "—")
        diagnostico = info.get("diagnostico", "—")

        frames = datos.get("frames", 0)
        emociones = datos.get("emociones_detectadas", 0)
        confianza = datos.get("confianza_promedio", "0%")
        dist = datos.get("distribucion_emociones", {}) or {}

        # Orden clásico
        orden = ["Happy","Neutral","Fear","Surprise","Sad","Angry","Disgust"]

        def _dist_html(d):
            # genera líneas "Happy —" o "Happy 16.5% (30)"
            rows = []
            for k in orden:
                v = d.get(k, "—")
                rows.append(f'<div style="margin:2px 0;">{k}: <b>{v}</b></div>')
            return "\n".join(rows)

        return f"""
        <html>
        <body style="font-family:Arial,Helvetica,sans-serif;background:#f5f7fb;margin:0;padding:24px;">
        <div style="max-width:680px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;
                    box-shadow:0 4px 16px rgba(0,0,0,.06);">
            <div style="background:linear-gradient(90deg,#4c6ef5,#845ef7);color:#fff;padding:18px 22px;">
            <h2 style="margin:0;font-weight:700;">Análisis Emocional</h2>
            <div style="opacity:.9;font-size:13px;margin-top:4px;">Sistema de Análisis Multimodal para Niños con Discapacidad</div>
            </div>

            <div style="padding:20px 22px 8px 22px;">
            <h3 style="margin:0 0 8px;color:#1e293b;">👤 Información del Participante</h3>
            <div style="line-height:1.6;color:#0f172a;">
                <div><b>Nombre:</b> {nombre}</div>
                <div><b>Edad:</b> {edad}</div>
                <div><b>Contexto:</b> {contexto}</div>
                <div><b>Rol Usuario:</b> {rol}</div>
                <div><b>Diagnóstico:</b> {diagnostico}</div>
            </div>
            </div>

            <hr style="border:none;border-top:1px solid #eef2f7;margin:12px 22px;">

            <div style="padding:0 22px 8px 22px;">
            <h3 style="margin:0 0 8px;color:#1e293b;">📈 Resumen de Resultados</h3>
            <div style="display:flex;gap:16px;flex-wrap:wrap;">
                <div style="flex:1 1 180px;background:#f8fafc;border:1px solid #eef2f7;border-radius:10px;padding:12px;">
                <div style="font-size:13px;color:#475569;">Frames Analizados</div>
                <div style="font-size:20px;font-weight:700;color:#0f172a;">{frames}</div>
                </div>
                <div style="flex:1 1 180px;background:#f8fafc;border:1px solid #eef2f7;border-radius:10px;padding:12px;">
                <div style="font-size:13px;color:#475569;">Emociones Detectadas</div>
                <div style="font-size:20px;font-weight:700;color:#0f172a;">{emociones}</div>
                </div>
                <div style="flex:1 1 180px;background:#f8fafc;border:1px solid #eef2f7;border-radius:10px;padding:12px;">
                <div style="font-size:13px;color:#475569;">Confianza Promedio</div>
                <div style="font-size:20px;font-weight:700;color:#16a34a;">{confianza}</div>
                </div>
            </div>
            </div>

            <div style="padding:8px 22px 4px 22px;">
            <h3 style="margin:6px 0 8px;color:#1e293b;">😊 Distribución de Emociones</h3>
            <div style="background:#fff;border:1px solid #eef2f7;border-radius:10px;padding:12px;">
                {_dist_html(dist)}
            </div>
            </div>

            <div style="padding:10px 22px 22px 22px;">
            <h3 style="margin:8px 0 8px;color:#1e293b;">📎 Archivos Adjuntos</h3>
            <div style="line-height:1.7;color:#0f172a;">
                ✓ Histograma de emociones (PNG)<br>
                ✓ Análisis temporal (Heatmap - PNG)<br>
                ✓ Análisis de confianza (PNG)<br>
                ✓ Datos completos (CSV)<br>
                ✓ Reporte detallado (JSON)<br>
                ✓ Resumen ejecutivo (TXT)
            </div>
            <div style="margin-top:14px;font-size:12px;color:#64748b;text-align:center;">
                Enviado automáticamente por <b>EmoKids</b> © 2025
            </div>
            </div>
        </div>
        </body>
        </html>
        """



    # --------------------------------------------------
    # 2️⃣ Aliasing de claves de archivos
    # --------------------------------------------------
    def _apply_aliases(self, archivos: Dict) -> Dict:
        archivos = archivos or {}
        alias_candidates = {
            "heatmap": archivos.get("heatmap") or archivos.get("timeline") or archivos.get("timeline_path"),
            "confianza": archivos.get("confianza") or archivos.get("dashboard") or archivos.get("dashboard_path"),
            "resumen": archivos.get("resumen") or archivos.get("reporte") or archivos.get("reporte_path"),
            "histograma": archivos.get("histograma") or archivos.get("histograma_path"),
            "html": archivos.get("html") or archivos.get("html_path"),
            "csv": archivos.get("csv") or archivos.get("csv_path"),
            "json": archivos.get("json") or archivos.get("json_path"),
        }
        for k, v in alias_candidates.items():
            if v and not archivos.get(k):
                archivos[k] = v
        return archivos

    # --------------------------------------------------
    # 3️⃣ Adjuntar archivo
    # --------------------------------------------------
    def _attach_file(self, mensaje: MIMEMultipart, path: str) -> bool:
        try:
            if not path or not os.path.exists(path):
                self.logger.warning(f"No se encontró el archivo: {path}")
                return False
            filename = os.path.basename(path)
            with open(path, "rb") as f:
                mime_part = MIMEBase("application", "octet-stream")
                mime_part.set_payload(f.read())
            encoders.encode_base64(mime_part)
            mime_part.add_header("Content-Disposition", f'attachment; filename="{filename}"')
            mensaje.attach(mime_part)
            self.logger.info(f"✓ Adjuntado: {filename}")
            return True
        except Exception as e:
            self.logger.error(f"No se pudo adjuntar {path}: {e}")
            return False

    # --------------------------------------------------
    # 4️⃣ Verificación de conexión
    # --------------------------------------------------
    def verificar_conexion(self) -> bool:
        try:
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=15) as srv:
                srv.starttls()
                self.logger.info(f"Conectado a {self.smtp_server}:{self.smtp_port} con TLS")
                if self.sender_email and self.sender_password:
                    srv.login(self.sender_email, self.sender_password)
                    self.logger.info("Login SMTP OK")
                else:
                    self.logger.warning("No hay credenciales para probar login.")
                return True
        except smtplib.SMTPAuthenticationError as e:
            self.logger.error(f"Credenciales inválidas: {e}")
            return False
        except Exception as e:
            self.logger.error(f"No se pudo conectar/autenticar: {e}")
            return False

    # --------------------------------------------------
    # 5️⃣ Enviar correo completo
    # --------------------------------------------------
    def enviar_reporte(self, to_list: List[str], asunto: str, info_personal: Dict, datos_analisis: Dict, archivos: Dict[str, str], cc: Optional[List[str]] = None) -> bool:
        """
        Envía el reporte con cuerpo HTML profesional y archivos adjuntos.
        """
        all_rcpts = to_list + (cc or [])

        # 1. Generar los cuerpos del mensaje
        # Obtenemos el cuerpo HTML completo que genera la vista 'aaa'
        cuerpo_html_completo = self._compose_html(info_personal=info_personal, datos_analisis=datos_analisis)
        # Cuerpo de texto plano para clientes de correo sin soporte HTML (fallback)
        cuerpo_textual_simple = "Reporte de Análisis Emocional adjunto. Por favor, vea la versión HTML para el formato completo." 

        # 2. Mime principal: 'mixed' (Contenedor para el cuerpo + adjuntos)
        msg = MIMEMultipart("mixed") 
        msg["From"] = self.sender_email
        msg["To"] = ", ".join(to_list)
        if cc:
            msg["Cc"] = ", ".join(cc)
        msg["Subject"] = asunto

        # 3. Mime del cuerpo: 'related' (Contiene HTML y la imagen del logo incrustada)
        msg_body = MIMEMultipart("related") 
        msg.attach(msg_body)

        # 4. Mime de alternativas: 'alternative' (Contiene HTML y texto plano)
        msg_alt = MIMEMultipart("alternative")
        msg_body.attach(msg_alt)

        # 5. Adjuntar texto plano y HTML al contenedor 'alternative'
        msg_alt.attach(MIMEText(cuerpo_textual_simple, "plain", "utf-8")) 
        msg_alt.attach(MIMEText(cuerpo_html_completo, "html", "utf-8")) 

        # 6. Adjuntar logo (imagen incrustada)
        logo_path = "assets/logo_emokids.png"
        if os.path.exists(logo_path):
            try:
                with open(logo_path, "rb") as f:
                    logo_part = MIMEImage(f.read())
                    logo_part.add_header('Content-ID', '<logo_emokids>')
                    logo_part.add_header('Content-Disposition', 'inline', filename=os.path.basename(logo_path))
                    msg_body.attach(logo_part) # Importante: adjuntar al contenedor 'related'
                    self.logger.info("✓ Logo incrustado (cid:logo_emokids)")
            except Exception as e:
                self.logger.warning(f"No se pudo incrustar el logo: {e}")
        import re
        skip_regex = re.compile(r"(?:^|[\\/])reporte_.*\.(?:html|json)$", re.I)
        skip_keys = {"reporte","reporte_path","html","html_path","json","json_path"}

        # 7. Adjuntar archivos (usando helper)
        skip_keys = {"reporte", "reporte_path", "html", "html_path", "json", "json_path"}  # si querés seguir salteando esos
        for key, path in (archivos or {}).items():
            try:
                if not path or not os.path.exists(path):
                    self.logger.info(f"(Skip) No existe: {path}")
                    continue
                if key in skip_keys:
                    self.logger.info(f"(Skip) {key}: {os.path.basename(path)}")
                    continue
                ok = self._attach_file(msg, path)  # <— ¡NO msg_mixed!
                if ok:
                    self.logger.info(f"✓ Adjunto: {os.path.basename(path)}")
                else:
                    self.logger.warning(f"Adjunto falló: {path}")
            except Exception as e:
                self.logger.warning(f"No pude adjuntar {path}: {e}")
        # 8. Envío
        try:
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=30) as srv:
                srv.ehlo(); srv.starttls(); srv.ehlo()
                srv.login(self.sender_email, self.sender_password)
                srv.send_message(msg, from_addr=self.sender_email, to_addrs=all_rcpts)
                self.logger.info("✅ Correo enviado (cuerpo HTML profesional + adjuntos).")
                return True
        except Exception as e:
            self.logger.error(f"❌ Falló el envío: {e}")
            return False



    @staticmethod
    def generar_instrucciones_gmail():
        """Imprime instrucciones para Gmail."""
        print("""
╔════════════════════════════════════════════════════════════════╗
║         CONFIGURAR ENVÍO DE EMAIL CON GMAIL                    ║
╚════════════════════════════════════════════════════════════════╝

1. Ve a myaccount.google.com
2. Selecciona "Seguridad" 
3. Habilita "Verificación en dos pasos"
4. Busca "Contraseñas de aplicación"
5. Selecciona "Correo" y "Windows"
6. Google generará una contraseña de 16 caracteres
7. Usa esa contraseña en la aplicación
        """)