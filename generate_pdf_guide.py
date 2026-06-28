import os
import numpy as np
import matplotlib.pyplot as plt

# ReportLab imports
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

# ═══════════════════════════════════════════════════════════
#  DIAGRAM GENERATION
# ═══════════════════════════════════════════════════════════

def generate_diagrams():
    print("Generating diagrams...")
    
    # 1. System Block Diagram
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.axis('off')
    
    # Draw boxes for ESP-01 and Arduino Uno
    esp = plt.Rectangle((0.08, 0.42), 0.38, 0.44, fill=True, color='#faf5ff', ec='#a855f7', lw=2)
    uno = plt.Rectangle((0.54, 0.42), 0.38, 0.44, fill=True, color='#eff6ff', ec='#3b82f6', lw=2)
    
    ax.add_patch(esp)
    ax.add_patch(uno)
    
    # Texts
    ax.text(0.27, 0.64, 'ESP-01 Master MCU\n(WiFi, Web Server,\nLittleFS CSV Log,\nEdge AI Inference\nLinear/MLP Models)', ha='center', va='center', fontweight='bold', color='#6b21a8', fontsize=8.5)
    ax.text(0.73, 0.64, 'Arduino Uno Slave\n(Analog LDR ADC,\nSimulated Voltage,\nServo PWM Drivers,\n16x2 LCD Output,\nBuzzer Melodies)', ha='center', va='center', fontweight='bold', color='#1e3a8a', fontsize=8.5)
    
    # Communication arrow
    ax.annotate('UART Serial\n(9600 bps)', xy=(0.54, 0.64), xytext=(0.46, 0.64),
                arrowprops=dict(arrowstyle="<->", color='#4b5563', lw=1.5),
                ha='center', va='center', fontsize=7.5, color='#4b5563', fontweight='bold')
    
    # External components
    wifi = plt.Rectangle((0.08, 0.1), 0.38, 0.2, fill=True, color='#f9fafb', ec='#6b7280', lw=1.2)
    lcd = plt.Rectangle((0.54, 0.1), 0.11, 0.2, fill=True, color='#f9fafb', ec='#6b7280', lw=1.2)
    motors = plt.Rectangle((0.67, 0.1), 0.11, 0.2, fill=True, color='#f9fafb', ec='#6b7280', lw=1.2)
    sensor = plt.Rectangle((0.80, 0.1), 0.12, 0.2, fill=True, color='#f9fafb', ec='#6b7280', lw=1.2)
    
    ax.add_patch(wifi)
    ax.add_patch(lcd)
    ax.add_patch(motors)
    ax.add_patch(sensor)
    
    ax.text(0.27, 0.2, 'WiFi Access Point\nDashboard Web Portal', ha='center', va='center', fontsize=7.5)
    ax.text(0.595, 0.2, '16x2 LCD\nDisplay', ha='center', va='center', fontsize=7.0)
    ax.text(0.725, 0.2, '2x Servos\n(H/V)', ha='center', va='center', fontsize=7.0)
    ax.text(0.86, 0.2, '4x LDRs\n+ Buzzer', ha='center', va='center', fontsize=7.0)
    
    # Connections
    ax.annotate('', xy=(0.27, 0.42), xytext=(0.27, 0.3), arrowprops=dict(arrowstyle="<->", color='#4b5563', lw=1))
    ax.annotate('', xy=(0.595, 0.42), xytext=(0.595, 0.3), arrowprops=dict(arrowstyle="<-", color='#4b5563', lw=1))
    ax.annotate('', xy=(0.725, 0.42), xytext=(0.725, 0.3), arrowprops=dict(arrowstyle="<-", color='#4b5563', lw=1))
    ax.annotate('', xy=(0.86, 0.42), xytext=(0.86, 0.3), arrowprops=dict(arrowstyle="->", color='#4b5563', lw=1))
    
    plt.title('Helios-AI System Hardware Block Diagram', fontsize=12, fontweight='bold', color='#1e3a8a')
    plt.tight_layout()
    plt.savefig('diagram_system_architecture.png', dpi=300)
    plt.close()
    
    # 2. LDR Placement / Shadow Divider Layout
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    ax.axis('off')
    
    # Draw cross divider
    ax.plot([0, 10], [5, 5], color='#4b5563', lw=5, zorder=2)
    ax.plot([5, 5], [0, 10], color='#4b5563', lw=5, zorder=2)
    
    # LDR circles
    ax.add_patch(plt.Circle((2.5, 7.5), 1.2, color='#fef08a', ec='#ca8a04', lw=1.5))
    ax.add_patch(plt.Circle((7.5, 7.5), 1.2, color='#fef08a', ec='#ca8a04', lw=1.5))
    ax.add_patch(plt.Circle((2.5, 2.5), 1.2, color='#fef08a', ec='#ca8a04', lw=1.5))
    ax.add_patch(plt.Circle((7.5, 2.5), 1.2, color='#fef08a', ec='#ca8a04', lw=1.5))
    
    # Text labels
    ax.text(2.5, 7.5, 'Top Left\nLDR A0', ha='center', va='center', fontweight='bold', color='#854d0e', fontsize=8.5)
    ax.text(7.5, 7.5, 'Top Right\nLDR A1', ha='center', va='center', fontweight='bold', color='#854d0e', fontsize=8.5)
    ax.text(2.5, 2.5, 'Bottom Left\nLDR A2', ha='center', va='center', fontweight='bold', color='#854d0e', fontsize=8.5)
    ax.text(7.5, 2.5, 'Bottom Right\nLDR A3', ha='center', va='center', fontweight='bold', color='#854d0e', fontsize=8.5)
    
    ax.text(5.0, 9.5, 'SHADOW\nDIVIDER', ha='center', va='center', fontweight='bold', color='#1e293b', fontsize=9)
    
    plt.xlim(0, 10)
    plt.ylim(0, 10)
    plt.title('Sensor Alignment & Shadow Divider Layout', fontsize=11, fontweight='bold', color='#1e3a8a')
    plt.tight_layout()
    plt.savefig('diagram_ldr_orientation.png', dpi=300)
    plt.close()
    
    # 3. MLP Neural Network Topology
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.axis('off')
    
    inputs = ['Norm LDR TL', 'Norm LDR TR', 'Norm LDR BL', 'Norm LDR BR']
    hidden = [f'H{i}' for i in range(8)]
    outputs = ['Horizontal Angle', 'Vertical Angle']
    
    input_y = np.linspace(0.15, 0.85, len(inputs))
    hidden_y = np.linspace(0.08, 0.92, len(hidden))
    output_y = np.linspace(0.3, 0.7, len(outputs))
    
    # Connections
    for iy in input_y:
        for hy in hidden_y:
            ax.plot([0.16, 0.48], [iy, hy], color='#d1d5db', alpha=0.45, linewidth=0.7)
            
    for hy in hidden_y:
        for oy in output_y:
            ax.plot([0.48, 0.82], [hy, oy], color='#e9d5ff', alpha=0.6, linewidth=1.0)
            
    # Nodes
    for i, y in enumerate(input_y):
        ax.plot(0.16, y, 'o', color='#3b82f6', markersize=11, zorder=3)
        ax.text(0.02, y, inputs[i], ha='left', va='center', fontweight='bold', fontsize=8.0, color='#1e3b8a')
        
    for j, y in enumerate(hidden_y):
        ax.plot(0.48, y, 'o', color='#a855f7', markersize=9, zorder=3)
        
    ax.text(0.48, 0.96, 'Hidden Layer (8 Neurons)', ha='center', va='bottom', fontsize=8, color='#6b21a8', fontweight='bold')
        
    for k, y in enumerate(output_y):
        ax.plot(0.82, y, 'o', color='#10b981', markersize=13, zorder=3)
        ax.text(0.98, y, outputs[k], ha='right', va='center', fontweight='bold', fontsize=8.5, color='#065f46')
        
    plt.title('Edge AI MLP Feedforward Neural Network', fontsize=12, fontweight='bold', color='#1e3a8a')
    plt.tight_layout()
    plt.savefig('diagram_mlp_network.png', dpi=300)
    plt.close()
    
    print("Diagrams generated successfully!")

# ═══════════════════════════════════════════════════════════
#  PDF GENERATION & NUMBERED CANVAS
# ═══════════════════════════════════════════════════════════

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        if self._pageNumber == 1:
            self.saveState()
            self.setFont("Helvetica-Bold", 10)
            self.setFillColor(colors.HexColor("#6b21a8"))
            self.drawCentredString(306, 45, "KISII SCHOOL — TECHNOLOGY DEPT")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#475569"))
            self.drawCentredString(306, 32, "All Rights Reserved © YSK 2026")
            self.restoreState()
            return
            
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#6b21a8"))
        
        # Header
        self.drawString(54, 752, "HELIOS-AI PREDICTIVE SOLAR TRACKER")
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        self.drawRightString(558, 752, "Technical & Operations Manual")
        
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 745, 558, 745)
        
        # Footer
        self.line(54, 52, 558, 52)
        self.drawString(54, 40, "KISII SCHOOL | Young Scientists Kenya 2026")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 40, page_text)
        
        self.restoreState()

def build_pdf(filename="Helios_AI_Technical_Manual.pdf"):
    print(f"Building PDF: {filename}...")
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=72,
        bottomMargin=72
    )

    styles = getSampleStyleSheet()
    
    # Custom Styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=26,
        leading=32,
        textColor=colors.HexColor("#6b21a8"),
        alignment=0,
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=17,
        textColor=colors.HexColor("#475569"),
        spaceAfter=30
    )
    
    meta_style = ParagraphStyle(
        'CoverMeta',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#1e293b")
    )
    
    h1_style = ParagraphStyle(
        'Heading1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#6b21a8"),
        spaceBefore=20,
        spaceAfter=10,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'Heading2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0ea5e9"),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceBefore=0,
        spaceAfter=8
    )
    
    bullet_style = ParagraphStyle(
        'Bullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#334155"),
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )

    story = []

    # ═══════════════════════════════════════════════════════════
    #  COVER PAGE
    # ═══════════════════════════════════════════════════════════
    
    story.append(Spacer(1, 40))
    d_table = Table([[""]], colWidths=[504])
    d_table.setStyle(TableStyle([
        ('LINEBELOW', (0,0), (-1,-1), 4, colors.HexColor("#6b21a8")),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0)
    ]))
    story.append(d_table)
    story.append(Spacer(1, 30))
    
    story.append(Paragraph("PREDICTIVE SOLAR OPTIMIZATION DEVICE (HELIOS-AI)", title_style))
    story.append(Paragraph("Dual-Axis Hardware Design, Intensity-Invariant LDR Calibration, and Real-Time Edge AI Neural Network Path Inference", subtitle_style))
    
    story.append(Spacer(1, 40))
    
    # Metadata Block
    meta_text = """
    <b>Lead Inventors:</b> Fidel Wafula & Kenya Rashid<br/>
    <b>Category:</b> Technology Division<br/>
    <b>School:</b> Kisii School (Kisii County, Kenya)<br/>
    <b>Exhibition:</b> Young Scientists Kenya (YSK) 2026 National Competition<br/>
    <b>Architecture:</b> ESP-01 Master (Edge AI Portal) + Arduino Uno Slave (Actuators)<br/>
    <b>Firmware Version:</b> Helios-AI Embedded Suite v1.1
    """
    story.append(Paragraph(meta_text, meta_style))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    #  CHAPTER 1: THEORETICAL PRINCIPLES
    # ═══════════════════════════════════════════════════════════
    
    story.append(Paragraph("1. Analytical Theory & Scientific Background", h1_style))
    
    theory_p1 = """
    Kenya's proximity to the equator gives it access to abundant solar energy. However, fixed-tilt solar panels waste up to 40% of potential daily irradiance due to the shifting angle of the sun and regional cloud formations. 
    Standard solar trackers use pairs of Light Dependent Resistors (LDRs) separated by a shadow divider to steer the panel reactively. While effective on clear days, these systems suffer from <b>cloud hunting jitter</b> during overcast weather, where motors jitter back and forth searching for diffuse light, wasting a substantial portion of the generated power.
    """
    story.append(Paragraph(theory_p1, body_style))
    
    story.append(Paragraph("Intensity-Invariant Light Normalization", h2_style))
    theory_p2 = """
    To solve the cloud hunting issue, Helios-AI introduces **Edge AI Predictive Modeling**. Instead of reactively comparing raw resistance values, the device logs light patterns across 4 quadrants. The LDR readings are normalized in the ESP-01 firmware to eliminate absolute brightness variations:
    """
    story.append(Paragraph(theory_p2, body_style))
    
    formula_style = ParagraphStyle(
        'FormulaStyle',
        parent=body_style,
        fontName='Helvetica-Oblique',
        fontSize=11,
        alignment=1,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=8,
        spaceAfter=8
    )
    story.append(Paragraph("Normalized LDR_{i} = LDR_{i} / ( LDR_{TL} + LDR_{TR} + LDR_{BL} + LDR_{BR} )", formula_style))
    
    theory_p3 = """
    By calculating normalized parameters, the input features represent the **relative spatial distribution of light** (sun direction) rather than overall intensity. Thus, cloud cover or a storm reduces total light, but the normalized ratios remain constant, allowing the predictive algorithm to output stable, optimal target angles without hunting.
    """
    story.append(Paragraph(theory_p3, body_style))
    
    story.append(Spacer(1, 10))
    story.append(Image("diagram_ldr_orientation.png", width=220, height=220))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<i>Figure 1.1: Physical quadrant orientation of the LDR sensors around the cross shadow divider.</i>", ParagraphStyle('Cap', parent=body_style, fontName='Helvetica-Oblique', fontSize=8, alignment=1)))
    story.append(Spacer(1, 10))
    
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    #  CHAPTER 2: HARDWARE CONFIGURATION
    # ═══════════════════════════════════════════════════════════
    
    story.append(Paragraph("2. System Hardware & Embedded Interfacing", h1_style))
    
    hw_p1 = """
    The device is designed as a split-architecture system consisting of two controllers communicating over UART. This ensures that time-critical sensor operations do not conflict with heavy networking, web serving, and OLED UI processing.
    """
    story.append(Paragraph(hw_p1, body_style))
    
    story.append(Spacer(1, 10))
    story.append(Image("diagram_system_architecture.png", width=340, height=200))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<i>Figure 2.1: Master/Slave split microcontroller architecture of the Helios-AI system.</i>", ParagraphStyle('Cap2', parent=body_style, fontName='Helvetica-Oblique', fontSize=8, alignment=1)))
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("ESP-01 Master Controller (Web & Inference)", h2_style))
    hw_p2 = """
    The ESP-01 (ESP8266) acts as the Master Controller. It manages the central user interface, local state machine, hosts the WiFi Access Point Portal (`192.168.4.1`), handles HTTP API endpoints, parses JSON parameters, and computes the Edge AI neural network feedforward algorithm.
    """
    story.append(Paragraph(hw_p2, body_style))
    
    story.append(Paragraph("Arduino Uno Slave co-processor (DAQ & Motors)", h2_style))
    hw_p3 = """
    The Arduino Uno acts as the dedicated measurement unit. Upon receiving a command over UART from the master:
    1. Read LDR sensors (A0-A3) and compile simulated voltage telemetry.
    2. Write horizontal and vertical servo commands.
    3. Update the local 16x2 LCD screen with operating mode, servo angles and simulated voltage.
    4. Play melodies via the pin 6 buzzer.
    """
    story.append(Paragraph(hw_p3, body_style))
    
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    #  CHAPTER 3: SOFTWARE & AI DETAILS
    # ═══════════════════════════════════════════════════════════
    
    story.append(Paragraph("3. Software Safeguards & Runtime Watchdogs", h1_style))
    
    sw_p1 = """
    Operating web servers, REST JSON parsers, file systems, and float-heavy neural network matrices on a resource-constrained microcontroller like the ESP-01 (with ~80KB RAM and 1MB Flash) can easily lead to memory leakage, heap fragmentation, and crash loops. 
    To prevent these issues, the master firmware implements the following safety constraints:
    """
    story.append(Paragraph(sw_p1, body_style))
    
    story.append(Paragraph("<b>1. RAM Heap Watchdog:</b>", h2_style))
    sw_p2 = """
    A background system task periodically checks available RAM. If the free heap falls below <b>6KB</b>, the system outputs warning diagnostics to Serial, halts processing, and performs an automatic software restart to clear memory fragmentation before a memory allocation crash occurs.
    """
    story.append(Paragraph(sw_p2, body_style))
    
    story.append(Paragraph("<b>2. CSV Data File Cap:</b>", h2_style))
    sw_p3 = """
    Data points gathered in the calibration studio are appended to a `/tracker_data.csv` file. If the file grows to **50KB** (representing approximately 1,200 points), saving is disabled. This prevents the filesystem from filling up and locking out web server file writes.
    """
    story.append(Paragraph(sw_p3, body_style))
    
    story.append(Spacer(1, 10))
    story.append(Image("diagram_mlp_network.png", width=340, height=190))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<i>Figure 3.1: Network topology of the embedded feedforward MLP model.</i>", ParagraphStyle('Cap3', parent=body_style, fontName='Helvetica-Oblique', fontSize=8, alignment=1)))
    
    story.append(Paragraph("<b>3. AI Diagnostics Chatspace & Digital Twin Anomaly Detection:</b>", h2_style))
    sw_p4 = """
    Helios-AI implements a robust, double-layered physical anomaly detection system to identify faulty or occluded solar panels:
    <br/><br/>
    <b>1. Rate-of-Change (Sudden Drop) Occlusion:</b> The Arduino slave firmware monitors the average LDR intensity at a 1Hz frequency using a rolling historical buffer. If average LDR drops by more than 50% within a 2-second window (going from a daylight level above 300 to below 185), a sudden cover anomaly is registered. The co-processor immediately sounds an urgent dual-beep acoustic alarm (850Hz) via the piezo buzzer and overrides the 16x2 LCD display to read <i>"ALERT: OCCLUDED / CHECK PANEL CELL"</i>.
    <br/><br/>
    <b>2. Multi-Panel Farm Baseline Comparison:</b> The ESP-01 Master maintains a dynamic daylight baseline tracking peak solar intensity. To prevent drift issues as evening approaches, the baseline decays by 0.5% every second down to a floor of 200. If the physical panel's average LDR drops below 35% of this daylight baseline while in daylight, it flags a physical occlusion anomaly.
    <br/><br/>
    These anomalies are transmitted in real-time, displayed on the Bento-style web portal, and can be diagnosed conversationalized via the high-fidelity <b>Gemini-style Chatspace</b> interface.
    """
    story.append(Paragraph(sw_p4, body_style))
    
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════
    #  CHAPTER 4: STEP-BY-STEP OPERATION
    # ═══════════════════════════════════════════════════════════
    
    story.append(Paragraph("4. Step-by-Step Operations Manual", h1_style))
    
    story.append(Paragraph("4.1 Startup and AP Connection", h2_style))
    op_p1 = """
    1. Power on the solar tracker. The Arduino LCD will display <i>"Helios-AI Portal Init..."</i> and play a welcome tune.
    2. Using a phone or laptop, scan for WiFi networks and connect to <b>SSID: Helios-AI-Portal</b> (Password: <code>solar1234</code>).
    3. Open a web browser and navigate to <b>http://192.168.4.1/</b> to access the Control Center.
    """
    story.append(Paragraph(op_p1, body_style))
    
    story.append(Paragraph("4.2 Calibration Logging", h2_style))
    op_p2 = """
    To collect training data:
    1. Select <b>Manual Mode</b> on the dashboard.
    2. Adjust the Horizontal and Vertical sliders until the solar panel directly faces the sun (cross divider shadow is centered).
    3. Click <b>Record Position</b>. The current LDR spatial distribution and matching servo positions are written to LittleFS.
    4. Move the panel to follow the sun path at different times of the day to collect various points (aim for 20-50 points).
    """
    story.append(Paragraph(op_p2, body_style))
    
    story.append(Paragraph("4.3 Model Training & Deployment", h2_style))
    op_p3 = """
    1. Click <b>Download Dataset</b> on the dashboard.
    2. Start the Helios-AI Training Server locally (`python app.py`) and upload your CSV.
    3. Select <b>Multi-layer Perceptron (MLP) Neural Network</b> and execute training. Confirm that the $R^2$ score is above 0.95.
    4. Click <b>Download model_params.json</b>.
    5. Back in the Helios-AI Web Portal, drag and drop `model_params.json` into the upload zone. The ESP-01 will write the parameters, parse the file, and beep successfully.
    """
    story.append(Paragraph(op_p3, body_style))
    
    story.append(Paragraph("4.4 Activating Edge AI Tracking", h2_style))
    op_p4 = """
    1. Click <b>AI-Edge Mode</b> on the dashboard.
    2. The ESP-01 starts executing the neural network calculations locally, predicting optimal angles from current LDR ratios, and streaming them to the servos.
    3. Verify that the tracker maintains alignment even during sudden shade or cloud cover.
    """
    story.append(Paragraph(op_p4, body_style))

    # Build the document
    doc.build(story, canvasmaker=NumberedCanvas)
    print("PDF build complete!")

if __name__ == "__main__":
    generate_diagrams()
    build_pdf()
