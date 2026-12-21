from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
W, H = 1920, 1080
NAVY = '#09065d'
BLUE = '#4a7cff'
PALE = '#edf4ff'
PALE2 = '#f7f9fd'
TEXT = '#24304a'
MUTED = '#65738d'
ORANGE = '#ffbd59'
GREEN = '#10b981'

def esc(s):
    return (s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))

def text(x, y, s, size=26, color=TEXT, weight=400, anchor='start'):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{esc(s)}</text>'

def rect(x,y,w,h,fill,rx=18,stroke='none',sw=1):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'

def png_render(svg, path):
    # SVG remains the editable master. Render the same authored text/shape elements
    # with Pillow so the repo also carries a preview without external dependencies.
    import re
    im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    font_path='C:/Windows/Fonts/arial.ttf'; bold_path='C:/Windows/Fonts/arialbd.ttf'
    def font(sz,bold=False): return ImageFont.truetype(bold_path if bold else font_path,sz)
    def color(v): return v
    for m in re.finditer(r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" rx="([\d.]+)" fill="([^"]+)"(?: stroke="([^"]+)" stroke-width="([\d.]+)")?/>',svg):
        x,y,w,h,r,fc,sc,sw=m.groups(); box=(float(x),float(y),float(x)+float(w),float(y)+float(h)); rr=float(r)
        d.rounded_rectangle(box,radius=rr,fill=fc,outline=None if sc=='none' else sc,width=max(1,int(float(sw or 1))))
    for m in re.finditer(r'<text x="([\d.]+)" y="([\d.]+)" font-family="Arial, sans-serif" font-size="([\d.]+)" font-weight="(\d+)" fill="([^"]+)" text-anchor="(start|middle|end)">([^<]*)</text>',svg):
        x,y,sz,wt,fc,anchor,raw=m.groups(); val=raw.replace('&amp;','&').replace('&lt;','<').replace('&gt;','>')
        f=font(int(float(sz)),int(wt)>=600); tw=d.textlength(val,font=f)
        xx=float(x)-(tw/2 if anchor=='middle' else tw if anchor=='end' else 0)
        d.text((xx,float(y)-int(float(sz))*.82),val,font=f,fill=fc)
    im.save(path)

def png_render_strip(svg, path):
    import re
    sw,sh=1920,370
    im=Image.new('RGB',(sw,sh),'white'); d=ImageDraw.Draw(im)
    def font(sz,bold=False): return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',sz)
    for m in re.finditer(r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" rx="([\d.]+)" fill="([^"]+)"(?: stroke="([^"]+)" stroke-width="([\d.]+)")?/>',svg):
        x,y,w,h,r,fc,sc,swid=m.groups(); d.rounded_rectangle((float(x),float(y),float(x)+float(w),float(y)+float(h)),radius=float(r),fill=fc,outline=None if sc=='none' else sc,width=max(1,int(float(swid or 1))))
    for m in re.finditer(r'<text x="([\d.]+)" y="([\d.]+)"(?: text-anchor="(start|middle|end)")? font-family="Arial,sans-serif" font-size="([\d.]+)"(?: font-weight="(\d+)")? fill="([^"]+)">([^<]*)</text>',svg):
        x,y,anchor,sz,wt,fc,raw=m.groups(); val=raw.replace('&amp;','&').replace('&lt;','<').replace('&gt;','>'); anchor=anchor or 'start'
        f=font(int(float(sz)),int(wt or 400)>=600); tw=d.textlength(val,font=f); xx=float(x)-(tw/2 if anchor=='middle' else tw if anchor=='end' else 0)
        d.text((xx,float(y)-int(float(sz))*.82),val,font=f,fill=fc)
    im.save(path)

def base(title, subtitle, page):
    a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', '<rect width="1920" height="1080" fill="#ffffff"/>']
    a += [f'<path d="M1570 1080 L1920 1080 L1920 300 L1810 240 Z" fill="#e7f1ff"/>',f'<path d="M1650 1080 L1920 1080 L1920 730 L1790 665 Z" fill="#5c78ff"/>']
    a += [rect(74,38,342,58,BLUE,29),text(104,76,'▣  TÌM HIỂU VÀ CHUẨN BỊ',23,'#ffffff',700)]
    a += [text(74,169,title,50,NAVY,700),f'<rect x="74" y="190" width="230" height="9" rx="4" fill="{BLUE}"/>', f'<rect x="304" y="190" width="180" height="9" rx="4" fill="#d9deeb"/>']
    a += [text(76,238,subtitle,23,MUTED,400)]
    a += [rect(0,1030,1920,50,NAVY,0), text(145,1063,'Báo cáo dự án · Nhóm 5',21,'#ffffff',400), '<line x1="440" y1="1055" x2="1710" y2="1055" stroke="#bfc7ec" stroke-width="2"/>',text(1800,1065,page,22,'#ffffff',700,'middle')]
    return a

def slide_truth():
    a=base('GROUND TRUTH: TẠO NHÃN TẠI SILVER','Nhãn phản ánh lượng bán ghi nhận theo SKU–tuần; tuần chưa đủ bằng chứng được giữ là chưa xác minh.','10A')
    # Four-step process
    xs=[78,535,992,1449]; labels=[('01','SalesOrders +','SalesOrderLines'),('02','Lọc giao dịch','đơn hoàn tất'),('03','Cộng Quantity','theo SKU–tuần'),('04','Silver giữ nhãn','Gold thêm đặc trưng')]
    for i,(x,(n,l1,l2)) in enumerate(zip(xs,labels)):
        a += [rect(x,276,390,118,PALE if i<3 else '#e8f8f3',18,'#c8d8ee',2),rect(x+18,294,48,48,BLUE if i<3 else '#159879',24),text(x+42,326,n,19,'#fff',700,'middle'),text(x+82,322,l1,24,NAVY,700),text(x+82,358,l2,22,TEXT,400)]
        if i<3: a += [text(x+414,346,'→',37,BLUE,700,'middle')]
    # Rule cards
    a += [rect(78,422,1150,484,'#ffffff',18,'#d5deed',2),rect(78,422,1150,56,NAVY,18),text(104,459,'QUY TẮC TẠO VÀ SỬ DỤNG NHÃN',24,'#ffffff',700)]
    rows=[('Grain','Một dòng cho mỗi (SKU_ID, WeekStart); WeekStart là thứ Hai.'),('WeeklyQuantity','Tổng Quantity của dòng bán hợp lệ thuộc đơn hoàn tất, trong tuần Hai–Chủ nhật.'),('Tuần có giao dịch','Dùng lượng bán quan sát được làm target; không trừ hàng trả theo định nghĩa hiện tại.'),('Không thấy giao dịch','Chỉ gán 0 nếu SKU đang hoạt động và log cả tuần đầy đủ; nếu thiếu bằng chứng thì giữ NULL.'),('Gold & mô hình','Gold bổ sung đặc trưng lịch sử/nhóm/ước lượng; giá trị ước lượng không thay nhãn thật.'),('Đánh giá','Fit/chấm trên nhãn đủ điều kiện; so sánh Raw và Raw + Enriched trên cùng cohort.')]
    yy=518
    for i,(k,v) in enumerate(rows):
        if i%2==0: a += [rect(94,yy-28,1118,58,PALE2,8)]
        a += [text(112,yy,k,20,NAVY,700),text(365,yy,v,18,TEXT,400)]
        yy+=62
    # KPI area
    a += [rect(1260,422,580,484,'#f5f8ff',18,'#d5deed',2),text(1290,466,'PANEL GROUND TRUTH',23,NAVY,700)]
    cards=[('117.260','SKU–tuần'),('68.317','nhãn dương quan sát'),('48.943','tuần chưa xác minh')]
    yy=500
    for val,lab in cards:
        a += [rect(1290,yy,520,91,'#ffffff',14,'#dfe6f3',1),text(1320,yy+42,val,34,BLUE,700),text(1320,yy+72,lab,19,TEXT,400)]
        yy+=105
    a += [rect(1290,824,520,54,'#fff2d9',12),text(1310,858,'Verified zero hiện có: 0',20,'#8a5200',700)]
    a += [rect(78,927,1762,74,NAVY,16),text(106,958,'KẾT LUẬN',19,'#a9c5ff',700),text(245,958,'Silver xác định ground truth; Gold làm giàu đặc trưng dự báo.',23,'#ffffff',700),text(245,986,'Giữ NULL khi chưa xác minh để không biến “không biết” thành “bán bằng 0”.',19,'#ffffff',400)]
    return ''.join(a+['</svg>'])

def slide_split():
    a=base('CHIA TẬP THEO THỜI GIAN','Sau khi xác định nhãn SKU–tuần tại Silver, các mốc thời gian được giữ nguyên thứ tự để mô phỏng dự báo tương lai.','10B')
    # timeline
    a += [rect(78,276,1762,228,'#f7f9fd',20,'#d7e0ee',2),text(108,319,'130 TUẦN · 03/07/2023 — 22/12/2025',23,NAVY,700)]
    x0=140; y=365; total=1630
    widths=[total*91/130,total*19/130,total*20/130]; colors=['#2f6688',ORANGE,'#aab5c1']; names=['TRAIN · 91 TUẦN','VALIDATION · 19 TUẦN','TEST · 20 TUẦN']
    cur=x0
    for w,c,n in zip(widths,colors,names):
        a += [rect(cur,y,w,60,c,14),text(cur+w/2,y+39,n,22,'#ffffff' if c!=ORANGE else '#623900',700,'middle')]
        cur+=w
    dates=[('03/07/2023',x0),('24/03/2025',x0+widths[0]),('04/08/2025',x0+widths[0]+widths[1]),('22/12/2025',x0+total)]
    for label,x in dates:
        a += [f'<line x1="{x}" y1="430" x2="{x}" y2="447" stroke="#6f8093" stroke-width="2"/>',text(x,476,label,17,MUTED,700,'middle')]
    # three role cards
    info=[('TRAIN','Học tham số mô hình','Fit tiền xử lý và mô hình trên Train trong mỗi lượt tuning.','44.927 nhãn quan sát'),('VALIDATION','Chọn cấu hình','So sánh mô hình/siêu tham số theo MAE; không dùng Test để chọn.','10.997 nhãn quan sát'),('TEST','Đánh giá cuối','Chấm sau khi khóa lựa chọn; kết quả Test trong báo cáo là hồi cứu.','12.393 nhãn quan sát')]
    starts=[78,672,1266]
    for i,(title,sub,desc,count) in enumerate(info):
        x=starts[i]; c=[BLUE,'#e9a13b','#8899aa'][i]
        a += [rect(x,540,546,246,'#ffffff',18,'#d5deed',2),rect(x,540,546,53,c,18),text(x+24,575,title,22,'#ffffff',700),text(x+26,630,sub,24,NAVY,700),text(x+26,672,desc,18,TEXT,400),rect(x+24,718,498,46,PALE,10),text(x+42,749,count,18,NAVY,700)]
    # Leakage and loop note
    a += [rect(78,822,1114,166,'#edf5ff',18,'#cbdcf0',2),text(106,861,'CHỐNG RÒ RỈ DỮ LIỆU',22,NAVY,700),text(106,899,'• Không shuffle: mốc sau luôn nằm sau mốc trước.',18,TEXT,400),text(106,930,'• Với tuần mục tiêu t, đặc trưng chỉ dùng thông tin đến t−1.',18,TEXT,400),text(106,961,'• Nhãn NULL không dùng để fit/chấm; Test không quay lại tuning.',18,TEXT,400)]
    a += [rect(1220,822,620,166,NAVY,18),text(1250,861,'QUY ƯỚC RUN A',22,'#a9c5ff',700),text(1250,899,'Seed 317 · dự báo tuần kế tiếp (H=1)',19,'#ffffff',700),text(1250,930,'Một lần chia: 91 / 19 / 20 tuần.',18,'#ffffff',400),text(1250,961,'Sáu rolling-origin được trình bày ở slide kế tiếp.',18,'#ffffff',400)]
    return ''.join(a+['</svg>'])

for name, maker in [('ground_truth_silver_slide',slide_truth),('temporal_split_run_A_slide',slide_split)]:
    svg=maker()
    (OUT/f'{name}.svg').write_text(svg,encoding='utf-8')
    png_render(svg,OUT/f'{name}.png')
    print(name)

strip=(OUT/'silver_preprocessing_summary_strip.svg').read_text(encoding='utf-8')
png_render_strip(strip,OUT/'silver_preprocessing_summary_strip.png')
print('silver_preprocessing_summary_strip')
