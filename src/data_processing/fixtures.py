import pandas as pd

stories={
'Technology':['Engineers launch efficient AI chips for cloud computing','Researchers improve robot navigation with machine learning','Software teams release a secure mobile operating system','A data center expands capacity for artificial intelligence','Cybersecurity researchers identify dangerous network vulnerabilities','A startup builds a helpful language model for accessibility','A semiconductor factory tests advanced computer processors','Developers improve battery life using smart software'],
'Finance':['Investors welcome strong quarterly earnings and rising revenue','Banks report weak profits as borrowing costs rise','Stock markets recover after an encouraging inflation report','A central bank reviews interest rates and monetary policy','A company issues bonds to fund corporate expansion','Analysts warn of losses in volatile equity markets','A pension fund diversifies its investment portfolio','Retail investors celebrate excellent dividend growth'],
'Politics':['Lawmakers debate a new election reform bill','The senate approves a popular public spending proposal','Voters criticize a controversial government policy','A mayor announces a successful housing initiative','Candidates discuss immigration policy during a debate','Parliament reviews legislation on voting rights','Officials negotiate a difficult budget agreement','A city council welcomes bipartisan support for transit'],
'Sports':['The football team celebrates a thrilling championship victory','A basketball coach reviews a disappointing playoff defeat','A tennis player wins an exciting tournament final','Baseball players prepare for the upcoming season','A soccer club signs a talented new goalkeeper','A runner suffers a painful injury during training','The hockey league announces its tournament schedule','Athletes celebrate an outstanding record at the track meet'],
'Wellness':['Doctors recommend healthy exercise and balanced nutrition','A clinic launches a helpful mental health program','Researchers warn of harmful effects of poor sleep','A hospital improves access to preventive care','Nutrition experts discuss vegetables and heart health','Therapists explain effective stress management techniques','A study examines the benefits of regular walking','Patients report positive recovery after physical therapy'],
'Entertainment':['A film festival celebrates excellent independent cinema','A musician releases a popular new album','Critics dislike a disappointing television drama','An actor joins the cast of an upcoming comedy','A theater announces a new stage production','A director wins a prestigious film award','A streaming service cancels an unpopular series','Fans enjoy a wonderful concert by a local band']}

def fixture_data():
    rows=[]
    for cat,titles in stories.items():
        for j,t in enumerate(titles):
            # Add category-specific context for a meaningful small fixture; not a real article.
            context={'Technology':'Digital technology and computing innovation.','Finance':'Financial markets and business investment.','Politics':'Government policy and public elections.','Sports':'Athletic competition and team sports.','Wellness':'Health care and personal wellness.','Entertainment':'Film, music and entertainment media.'}[cat]
            rows.append(dict(article_id=len(rows)+1,title=t,content=context,category=cat,date=pd.Timestamp('2022-01-01')+pd.Timedelta(days=30*j),source='Synthetic fixture'))
    return pd.DataFrame(rows)
