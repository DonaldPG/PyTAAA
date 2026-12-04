'''
Created on May 12, 202

@author: donaldpg
'''
import os
import datetime
from typing import Optional, Tuple
import pandas as pd
import pandas_market_calendars as mcal
from functions.ta.utils import strip_accents

class webpage_companies_extractor:
    Url = None

    def __init__(self, url: str) -> None:
        self.__url = url

    def get_companies_list(self, current_portfolio: Optional[list] = None) -> Tuple[list, list]:
        dfs = pd.read_html(self.__url, header=0)
        first_table = dfs[2]
        company_names = first_table
        symbols = list(company_names['Ticker'].values)
        companyNames = list(company_names['Company'].values)
        return symbols, companyNames


# '''
# def readSymbolList(filename, verbose=False):
#     # Get the Data
#     from functions.quotes_for_list_adjClose import get_Naz100List, get_SP500List
#     try:
#         print(" ...inside readSymbolList... filename = ", filename)
#         infile = open(filename,"r")
#     except:
#         symbol_directory = os.path.join( os.getcwd(), "symbols" )
#         # the symbols list doesn't exist. generate from the web.
#         if 'SP500' in filename:
#             symbol_file = "SP500_Symbols.txt"
#             symbols_file = os.path.join( symbol_directory, symbol_file )
#             open(symbols_file, 'a').close()
#             symbolList, _, _ = get_SP500List( verbose=True )
#             infile.close()
#             infile = open(filename,"r")
#         elif 'Naz100' in filename:
#             symbol_file = "Naz100_Symbols.txt"
#             symbols_file = os.path.join( symbol_directory, symbol_file )
#             open(symbols_file, 'a').close()
#             symbolList, _, _ = get_Naz100List( verbose=True )

#     symbols = []

#     content = infile.read()
#     number_lines = len(content.split("\n"))
#     if number_lines == 0:
#         symbol_directory = os.path.join( os.getcwd(), "symbols" )
#         # the symbols list doesn't exist. generate from the web.
#         if 'SP500' in filename:
#             symbol_file = "SP500_Symbols.txt"
#             symbols_file = os.path.join( symbol_directory, symbol_file )
#             open(symbols_file, 'a').close()
#             symbolList, _, _ = get_SP500List( verbose=True )
#         elif 'Naz100' in filename:
#             symbol_file = "Naz100_Symbols.txt"
#             symbols_file = os.path.join( symbol_directory, symbol_file )
#             open(symbols_file, 'a').close()
#             symbolList, _, _ = get_Naz100List( verbose=True )

#     infile.close()
#     infile = open(filename,"r")

#     while infile:
#         line = infile.readline()
#         s = line.split()
#         n = len(s)
#         if n != 0:
#             for i in range(len(s)):
#                 s[i] = s[i].replace('.','-')
#                 symbols.append(s[i])
#         else:
#             break

#     # ensure that there are no duplicate tickers
#     symbols = list( set( symbols ) )

#     # sort list of symbols
#     symbols.sort()

#     # print list of symbols
#     if verbose:
#         print("number of symbols is ",len(symbols))
#         print(symbols)

#     return symbols
# '''


def readSymbolList(filename: str, json_fn: str, verbose: bool = False) -> list:
    # Get the Data
    from functions.GetParams import get_symbols_file
    existing_symbols_file = get_symbols_file(json_fn)
    try:
        print(" ...inside readSymbolList... filename = ", filename)
        infile = open(filename,"r")
    except OSError:
        from functions.quotes_for_list_adjClose import get_Naz100List, get_SP500List
        symbol_directory = os.path.join( os.getcwd(), "symbols" )
        # the symbols list doesn't exist. generate from the web.
        if 'SP500' in filename:
            symbol_file = "SP500_Symbols.txt"
            symbols_file = os.path.join( symbol_directory, symbol_file )
            open(symbols_file, 'a').close()
            symbolList, _, _ = get_SP500List(existing_symbols_file, verbose=True )
            infile.close()
            infile = open(filename,"r")
        elif 'Naz100' in filename:
            symbol_file = "Naz100_Symbols.txt"
            symbols_file = os.path.join( symbol_directory, symbol_file )
            open(symbols_file, 'a').close()
            symbolList, _, _ = get_Naz100List(existing_symbols_file, verbose=True )

    symbols = []

    content = infile.read()
    number_lines = len(content.split("\n"))
    if number_lines == 0:
        from quotes_for_list_adjClose import get_Naz100List, get_SP500List
        symbol_directory = os.path.join( os.getcwd(), "symbols" )
        # the symbols list doesn't exist. generate from the web.
        if 'SP500' in filename:
            symbol_file = "SP500_Symbols.txt"
            symbols_file = os.path.join( symbol_directory, symbol_file )
            open(symbols_file, 'a').close()
            symbolList, _, _ = get_SP500List(existing_symbols_file, verbose=True )
        elif 'Naz100' in filename:
            symbol_file = "Naz100_Symbols.txt"
            symbols_file = os.path.join( symbol_directory, symbol_file )
            open(symbols_file, 'a').close()
            symbolList, _, _ = get_Naz100List(existing_symbols_file, verbose=True )

    infile.close()
    infile = open(filename,"r")

    while infile:
        line = infile.readline()
        s = line.split()
        n = len(s)
        if n != 0:
            for i in range(len(s)):
                s[i] = s[i].replace('.','-')
                symbols.append(s[i])
        else:
            break

    # ensure that there are no duplicate tickers
    symbols = list( set( symbols ) )

    # sort list of symbols
    symbols.sort()

    # print list of symbols
    if verbose:
        print("number of symbols is ",len(symbols))
        print(symbols)

    return symbols


def read_symbols_list_local(json_fn: str, verbose: bool = False) -> list:

    # Get a list of stock tickers stored locally
    from functions.GetParams import get_symbols_file
    existing_symbols_file = get_symbols_file(json_fn)

    print(" ...inside readSymbolList... existing_symbols_file = ", existing_symbols_file)
    with open(existing_symbols_file, "r") as infile:

        symbols = []
        while infile:
            line = infile.readline()
            s = line.split()
            n = len(s)
            if n != 0:
                for i in range(len(s)):
                    s[i] = s[i].replace('.','-')
                    symbols.append(s[i])
            else:
                break

    # ensure that there are no duplicate tickers
    symbols = list( set( symbols ) )

    # remove CASH from the list, if present
    symbols = [symbol for symbol in symbols if symbol.lower() != 'cash']

    # sort list of symbols
    symbols.sort()

    # print list of symbols
    if verbose:
        print("number of symbols is ",len(symbols))
        print(symbols)

    return symbols


def read_company_names_local(json_fn: str, verbose: bool = False) -> Tuple[list, list]:

    # Get a list of stock tickers stored locally
    from functions.GetParams import get_symbols_file
    existing_company_names_fn = get_symbols_file(json_fn).replace(
            "Naz100_symbols", "companyNames"
        ).replace(
            "SP500_Symbols", "companyNames"
    )
    symbol_folder = os.path.split(get_symbols_file(json_fn))[0]
    if "Naz100".lower() in symbol_folder.lower():
        existing_company_names_fn = os.path.join( symbol_folder, "Naz100_companyNames.txt" )
    elif "SP500".lower() in symbol_folder.lower():
        existing_company_names_fn = os.path.join( symbol_folder, "SP500_companyNames.txt" )

    print(" ...inside readSymbolList... existing_company_names_fn = ", existing_company_names_fn)
    with open(existing_company_names_fn, "r") as infile:
        lines = infile.readlines()
    lines = [x.split("\n")[0] for x in lines]
    lines.sort()

    symbols = []
    company_names = []
    for i in range(len(lines)):
        s = lines[i].split(";")
        symbols.append(s[0])
        company_names.append(s[1])

    # ensure that there are no duplicate tickers while maintaining symbol-company correspondence
    seen_symbols = set()
    unique_symbols = []
    unique_company_names = []
    
    for symbol, company_name in zip(symbols, company_names):
        if symbol not in seen_symbols:
            seen_symbols.add(symbol)
            unique_symbols.append(symbol)
            unique_company_names.append(company_name)
    
    symbols = unique_symbols
    company_names = unique_company_names

    # print list of symbols
    if verbose:
        print("number of symbols is ",len(symbols))
        print(symbols)

    return symbols, company_names


def read_symbols_list_web(
    json_fn: str, verbose: bool = True, write_files: bool = True
) -> Tuple[list, list]:

    import os
    # determine if SP500 or Naz100
    from functions.GetParams import get_symbols_file
    existing_symbols_file = get_symbols_file(json_fn)
    symbol_folder, symbol_fn = os.path.split(existing_symbols_file)


    if "Naz100_symbols".lower() in existing_symbols_file.lower():

        ###
        ### Query nasdaq.com for updated list of stocks in Nasdaq 100 index.
        ### Return list with stock tickers.
        ###
        import urllib.request, urllib.parse, urllib.error
        from bs4 import BeautifulSoup

        ###
        ### get current symbol list from wikipedia website
        ###
        symbolList = [] # store all of the records in this list
        companyNamesList = []
        data=[]

        base_url = 'https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies'

        try:
            # Wikipedia is the primary source for Naz100 constituents.
            req = urllib.request.Request(
                base_url,
                headers={
                    'User-Agent': (
                        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                        'AppleWebKit/537.36 (KHTML, like Gecko) '
                        'Chrome/91.0.4472.124 Safari/537.36'
                    )
                }
            )
            soup = BeautifulSoup(
                urllib.request.urlopen(req, timeout=15).read(),
                "lxml"
            )
            t = soup.find("table", {"id": "constituents"})

            print("... got web content from Wikipedia")
            print("... ran beautiful soup on web content")

            if t is None:
                raise ValueError("Could not find Wikipedia constituents table")

            rows = []
            for row in t.find_all('tr'):
                cols = [ele.text.strip() for ele in row.find_all('td')]
                if len(cols) < 2:
                    continue

                # Wikipedia column order can vary; detect ticker column.
                col0 = cols[0].strip().upper().replace('.', '-')
                col1 = cols[1].strip().upper().replace('.', '-')
                is_ticker0 = (
                    col0
                    and col0[0].isalpha()
                    and all(ch.isalnum() or ch == '-' for ch in col0)
                    and len(col0) <= 10
                )
                is_ticker1 = (
                    col1
                    and col1[0].isalpha()
                    and all(ch.isalnum() or ch == '-' for ch in col1)
                    and len(col1) <= 10
                )

                if is_ticker0 and not is_ticker1:
                    symbol_name = col0
                    company_name = strip_accents(cols[1])
                elif is_ticker1 and not is_ticker0:
                    symbol_name = col1
                    company_name = strip_accents(cols[0])
                elif is_ticker0 and is_ticker1:
                    # Prefer the first column when both look like symbols.
                    symbol_name = col0
                    company_name = strip_accents(cols[1])
                else:
                    # Skip non-data rows.
                    continue

                rows.append((symbol_name, company_name))

            rows.sort(key=lambda x: x[0])
            symbolList = [sym for sym, _ in rows]
            companyNamesList = [name for _, name in rows]

            if verbose:
                for _symbol, _company in zip(symbolList, companyNamesList):
                    print(
                        " ...symbol_name=" + '{0: <5}'.format(_symbol)
                        + " ...company_name=" + _company
                    )

            print(
                f"... retrieved {len(symbolList)} Naz100 companies lists "
                "from Wikipedia"
            )
            print("\nsymbolList = ", symbolList)

        except (OSError, urllib.error.URLError, ValueError, Exception) as exc:
            # CSV is fallback-only when Wikipedia retrieval/parsing fails.
            print(f"... WARNING: Wikipedia Naz100 fetch failed: {exc}")
            print("... falling back to CSV constituents source")

            import pandas as pd

            url = (
                "https://yfiua.github.io/index-constituents/"
                "constituents-nasdaq100.csv"
            )
            df = pd.read_csv(url)
            df = df.sort_values(by='Symbol', ascending=True)
            symbolList = list(df["Symbol"].astype(str).str.upper())
            companyNamesList = list(df["Name"].astype(str))

            if verbose:
                for _symbol, _company in zip(symbolList, companyNamesList):
                    print(
                        " ...symbol_name=" + '{0: <5}'.format(_symbol)
                        + " ...company_name=" + _company
                    )

            print(
                f"... retrieved {len(symbolList)} Naz100 companies lists "
                "from CSV fallback"
            )
            print("\nsymbolList = ", symbolList)



            # import requests
            # base_url ='https://www.liberatedstocktrader.com/nasdaq-100-companies-list-sector-market-cap/'
            # headers = {
            #     "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            # }
            # response = requests.get(base_url, headers=headers)
            # soup = BeautifulSoup(response.text, "html.parser")

            # table_list = []
            # for table in soup.find_all("table"):
            #     table_list.append(table)
            # t1 = table_list[1]

            # print("... got web content")
            # print("... ran beautiful soup on web content")

            # symbolList = [] # store all of the records in this list
            # companyNamesList = []
            # data=[]
            # for row in t1.find_all('tr'):
            #     if str(row)==[]:
            #         continue
            #     if str(row)=="\n":
            #         continue
            #     if "<tr stye>" in str(row):
            #         continue
            #     col = row.find_all('td')
            #     cols = row.find_all('td')
            #     cols = [ele.text.strip() for ele in cols]
            #     data.append([ele for ele in cols if ele])
            #     if col==[]:
            #         continue
            #     company_name = data[-1][0].encode("utf8")
            #     if company_name[:3]=='MON':
            #         break

            #     company_name = strip_accents(data[-1][1])
            #     symbol_name = data[-1][0]

            #     if symbol_name.lower() == "ticker":
            #         continue

            #     if verbose:
            #         print(
            #             " ...symbol_name="+'{0: <5}'.format(symbol_name) + \
            #             " ...company_name=" + company_name
            #         )
            #     companyNamesList.append(company_name)
            #     symbolList.append(symbol_name)
            # print("... retrieved Naz100 companies lists from internet")
            # print("\nsymbolList = ", symbolList)

        '''
        except:
            import requests
            url_list = [
                #"https://markets.businessinsider.com/index/components/nasdaq_100",
                #"https://markets.businessinsider.com/index/components/nasdaq_100?p=1",
                "https://markets.businessinsider.com/index/components/nasdaq_100?p=2",
                #"https://markets.businessinsider.com/index/components/nasdaq_100?p=3",
            ]

            symbolList = [] # store all of the records in this list
            companyNamesList = []
            data=[]

            base_url = "https://markets.businessinsider.com/index/components/nasdaq_100"
            for base_url in url_list:
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                }
                response = requests.get(base_url, headers=headers)
                soup = BeautifulSoup(response.text, "html.parser")

                table_list = []
                for table in soup.find_all("table"):
                    table_list.append(table)
                t1 = table_list[0]

                print("... got web content")
                print("... ran beautiful soup on web content")

                for row in t1.find_all('tr'):
                    if str(row)==[]:
                        continue
                    if str(row)=="\n":
                        continue
                    if "<th class>" in str(row):
                        continue
                    col = row.find_all('td')
                    cols = row.find_all('td')
                    cols = [ele.text.strip() for ele in cols]
                    data.append([ele for ele in cols if ele])
                    ticker = str(row.find_all('a')).split("stocks/")[-1].split("-")[0]
                    if col==[]:
                        continue
                    company_name = data[-1][0].encode("utf8")
                    if company_name[:3]=='MON':
                        break

                    company_name = strip_accents(data[-1][0])
                    symbol_name = ticker.upper()

                    if symbol_name.lower() == "ticker":
                        continue

                    if verbose:
                        print(
                            " ...symbol_name="+'{0: <5}'.format(symbol_name) + \
                            " ...company_name=" + company_name
                        )
                    companyNamesList.append(company_name)
                    symbolList.append(symbol_name)
            print("... retrieved Naz100 companies lists from internet")
            print("\nsymbolList = ", symbolList)

        '''


        if len(companyNamesList) == 0:
            ###
            ### something didn't work. print message and return old list.
            ###
            print("\n\n\n")
            print("! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ")
            print(" Nasdaq sysmbols list did not get updated from web.")
            print(" ... check quotes_for_list_adjCloseVol.py in function 'get_Naz100List' ")
            print(" ... also check web at https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies")
            print("! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ")
            print("\n\n\n")

            symbolList, companyNamesList = read_company_names_local(json_fn)

    elif "SP500_symbols".lower() in existing_symbols_file.lower():

        ###
        ### Query wikipedia.com for updated list of stocks in S&P 500 index.
        ### Return list with stock tickers.
        ###
        #import urllib2
        import urllib.request, urllib.error, urllib.parse
        import requests
        import re
        from bs4 import BeautifulSoup
        import os
        import datetime
        import unicodedata

        ###
        ### get symbol list from previous period
        ###
        # symbol_directory = os.path.join( os.getcwd(), "symbols" )

        # symbol_file = "SP500_Symbols.txt"
        # symbols_file = os.path.join( symbol_directory, symbol_file )
        existing_symbols_file = get_symbols_file(json_fn)
        symbol_directory, symbol_file = os.path.split(existing_symbols_file)

        with open(existing_symbols_file, "r+") as f:
            old_symbolList = f.readlines()
        for i in range( len(old_symbolList) ) :
            old_symbolList[i] = old_symbolList[i].replace("\n","")

        ###
        ### get current symbol list from wikipedia website
        ###

        # base_url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
        # soup = BeautifulSoup( urllib.request.urlopen(base_url), "lxml" )
        # t = soup.find(
        #     "table",
        #     {
        #         "class" : "wikitable sortable sticky-header",
        #         "id": "constituents"
        #     }
        # )

        # print("... got web content")
        # print("... ran beautiful soup on web content")

        # symbolList = [] # store all of the records in this list
        # companyNamesList = []
        # data=[]
        # n_cos = 0
        # for row in t.find_all('tr'):
        #     if str(row)==[]:
        #         continue
        #     col = row.find_all('td')
        #     cols = row.find_all('td')
        #     cols = [ele.text.strip() for ele in cols]
        #     data.append([ele for ele in cols if ele])
        #     if col==[]:
        #         continue
        #     company_name = data[-1][1].encode("utf8")
        #     # if company_name[:3]=='MON':
        #     #     break
        #     company_name = unicodedata.normalize('NFD',data[-1][1]).encode('ascii', 'ignore').decode('ascii')
        #     symbol_name = data[-1][0].encode("utf8").decode('ascii')
        #     symbol_name = symbol_name.replace(".", "-")

        #     #print(str(row)+"\n ...company_name = "+company_name+"\n ...symbol_name="+symbol_name+"\n")
        #     print("  ...symbol_name=" + f'{symbol_name:<6}'+ " ...company_name = "+company_name)
        #     companyNamesList.append(company_name)
        #     symbolList.append(symbol_name)
        #     n_cos += 1
        # print("... retrieved " + str(n_cos) + " SP500 companies lists from internet")


        ### -----------------
        ### start of revised code
        ### -----------------
        ###
        ### Query wikipedia.com for updated list of stocks in S&P 500 index.
        ### Return list with stock tickers.
        ###
        #import urllib2
        import urllib.request, urllib.error, urllib.parse
        import requests
        import re
        from bs4 import BeautifulSoup
        import os
        import datetime
        import unicodedata

        ###
        ### get symbol list from previous period
        ###
        symbol_directory = os.path.split(existing_symbols_file)[0]

        symbol_file = "SP500_Symbols.txt"
        symbols_file = os.path.join( symbol_directory, symbol_file )
        with open(symbols_file, "r+") as f:
            old_symbolList = f.readlines()
        for i in range( len(old_symbolList) ) :
            old_symbolList[i] = old_symbolList[i].replace("\n","")

        ###
        ### get current symbol list from wikipedia website with enhanced error handling
        ###
        base_url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
        # Add User-Agent header to avoid 403 Forbidden errors from Wikipedia
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        try:
            req = urllib.request.Request(base_url, headers=headers)
            response = urllib.request.urlopen(req, timeout=15)
            soup = BeautifulSoup(response.read(), "lxml")
            print("... got web content (with headers)")
        except (OSError, urllib.error.URLError):
            try:
                soup = BeautifulSoup( urllib.request.urlopen(base_url), "lxml" )
                print("... got web content (basic request)")
            except Exception as e:
                print(f"... ERROR: Could not fetch Wikipedia page: {e}")
                print("... Using local symbol list instead")
                symbolList = old_symbolList
                companyNamesList = []
                soup = None
        
        if soup is not None:
            print("... ran beautiful soup on web content")

            # Search 1: id alone — most stable; Wikipedia class names change
            # but the id="constituents" has been consistent.
            t = soup.find("table", {"id": "constituents"})
            if t is not None:
                print("... found constituents table by id")

            # Search 2: any wikitable whose header row contains 'Symbol' and
            # 'Security' — guards against Wikipedia renaming the id.
            if t is None:
                print("... id='constituents' not found; trying content search...")
                for table in soup.find_all("table", {"class": "wikitable"}):
                    rows = table.find_all('tr')
                    if len(rows) > 400:
                        header_text = str(rows[0]).lower()
                        if 'symbol' in header_text and 'security' in header_text:
                            t = table
                            print(
                                f"... found table with {len(rows)} rows "
                                "via header-content detection"
                            )
                            break

            symbolList = [] # store all of the records in this list
            companyNamesList = []
            data=[]

            # Check if table was found before attempting to parse
            if t is not None:
                for row in t.find_all('tr'):
                    if str(row)==[]:
                        continue
                    col = row.find_all('td')
                    cols = row.find_all('td')
                    cols = [ele.text.strip() for ele in cols]
                    data.append([ele for ele in cols if ele])
                    if col==[]:
                        continue
                    
                    # Skip if not enough columns
                    if len(data[-1]) < 2:
                        continue
                    
                    try:
                        company_name = unicodedata.normalize('NFD',data[-1][1]).encode('ascii', 'ignore').decode('ascii')
                        symbol_name = data[-1][0].encode("utf8").decode('ascii')
                        symbol_name = symbol_name.replace(".", "-")

                        # Skip empty or header rows
                        if not symbol_name or symbol_name.lower() in ['symbol', 'ticker', '', 'company']:
                            continue
                        
                        if verbose:
                            print(
                                " ...symbol_name="+'{0: <5}'.format(symbol_name) + \
                                " ...company_name=" + company_name
                            )
                        companyNamesList.append(company_name)
                        symbolList.append(symbol_name)
                    except (IndexError, UnicodeDecodeError, AttributeError) as e:
                        if verbose:
                            print(f"... error processing row: {e}")
                        continue
            else:
                print("... WARNING: Could not find table on Wikipedia page. Using local list.")
                symbolList = old_symbolList
            
            if len(symbolList) > 0:
                print(f"... retrieved {len(symbolList)} SP500 companies from internet")
            else:
                print("... WARNING: No symbols retrieved, using local list")
                symbolList = old_symbolList

        if write_files:
            companyName_file = os.path.join(
                symbol_directory, "SP500_companyNames.txt"
            )
            tmp_cn = f"{companyName_file}.tmp.{os.getpid()}"
            with open(tmp_cn, "w") as f:
                for i in range(len(symbolList)):
                    if i < len(companyNamesList):
                        f.write(symbolList[i] + ";" + companyNamesList[i] + "\n")
                    else:
                        f.write(symbolList[i] + ";\n")
            os.replace(tmp_cn, companyName_file)
            print("... wrote SP500_companyNames.txt")

        ### -----------------
        ### end of revised code
        ### -----------------

    return companyNamesList, symbolList



def get_symbols_changes(json_fn: str, verbose: bool = False) -> Tuple[list, list, list]:

    from functions.GetParams import get_hdf_store, get_symbols_file
    from functions.hdf_lock import acquire_hdf_lock, record_pending_removals

    existing_symbols_file = get_symbols_file(json_fn)
    symbol_folder, symbol_fn = os.path.split(existing_symbols_file)

    # Resolve HDF5 path for lock-guarded pending-removals journaling.
    short_stem, _ = os.path.splitext(symbol_fn)
    hdf_override = get_hdf_store(json_fn)
    hdf5_path = (
        os.path.abspath(hdf_override)
        if hdf_override
        else os.path.join(symbol_folder, f"{short_stem}_.hdf5")
    )

    # get local symbols and company_name lists
    l_symbolList, l_companyNamesList = read_company_names_local(json_fn)

    # get current symbols and company_name lists WITHOUT disk side effects
    w_companyNamesList, w_symbolList = read_symbols_list_web(
        json_fn, verbose=verbose, write_files=False
    )

    # Parse date (both legacy dateToday for symbolsChanges.txt and ISO for journal).
    now_dt = datetime.datetime.now()
    dateToday = f"{now_dt.year}-{now_dt.month}-{now_dt.day}"
    today_iso = now_dt.date().isoformat()

    # Compute removals and additions BEFORE mutating any membership files.
    removedTickers = [t for t in l_symbolList if t not in w_symbolList]
    addedTickers = [t for t in w_symbolList if t not in l_symbolList]

    def _atomic_write_text(dest_path: str, content: str) -> None:
        tmp_path = f"{dest_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp_path, dest_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    # Journal removals strictly BEFORE writing companyNames.txt or *_Symbols.txt.
    with acquire_hdf_lock(hdf5_path):
        if removedTickers:
            record_pending_removals(
                symbol_folder,
                [(t, today_iso) for t in removedTickers],
                hdf5_path=hdf5_path,
            )

        # Atomically update companyNames.txt.
        if "Naz100".lower() in symbol_folder.lower():
            companyName_file = os.path.join(
                symbol_folder, "Naz100_companyNames.txt"
            )
        elif "SP500".lower() in symbol_folder.lower():
            companyName_file = os.path.join(
                symbol_folder, "SP500_companyNames.txt"
            )
        else:
            companyName_file = os.path.join(
                symbol_folder, f"{short_stem}_companyNames.txt"
            )
        cn_lines = [
            f"{w_symbolList[i]};{w_companyNamesList[i] if i < len(w_companyNamesList) else ''}\n"
            for i in range(len(w_symbolList))
        ]
        _atomic_write_text(companyName_file, "".join(cn_lines))

        # Update symbolsChanges.txt.
        if "Naz100".lower() in symbol_fn.lower():
            symbol_change_file = "Naz100_symbolsChanges.txt"
            symbol_file = "Naz100_Symbols.txt"
            fn_stem = "Naz100_symbols__"
        elif "SP500".lower() in symbol_fn.lower():
            symbol_change_file = "SP500_symbolsChanges.txt"
            symbol_file = "SP500_Symbols.txt"
            fn_stem = "SP500_symbols__"
        else:
            symbol_change_file = f"{short_stem}_symbolsChanges.txt"
            symbol_file = symbol_fn
            fn_stem = f"{short_stem}__"

        symbols_changes_file = os.path.join(symbol_folder, symbol_change_file)
        if os.path.exists(symbols_changes_file):
            with open(symbols_changes_file, "r", encoding="utf-8") as f:
                old_symbol_changesListText = f.read()
        else:
            old_symbol_changesListText = ""

        removedTickersText = "".join(
            f"\n{dateToday} Remove {t}" for t in removedTickers
        )
        addedTickersText = "".join(
            f"\n{dateToday} Add    {t}" for t in addedTickers
        )
        _atomic_write_text(
            symbols_changes_file,
            addedTickersText
            + removedTickersText
            + "\n"
            + old_symbol_changesListText,
        )

        print("****************")
        print("addedTickers = ", addedTickers)
        print("removedTickers = ", removedTickers)
        print("****************")

        # Always reconcile *_Symbols.txt against w_symbolList so a prior crash
        # between companyNames.txt and *_Symbols.txt heals automatically.
        symbols_file_path = os.path.join(symbol_folder, symbol_file)
        existing_on_disk: list[str] = []
        if os.path.exists(symbols_file_path):
            with open(symbols_file_path, "r", encoding="utf-8") as fh:
                existing_on_disk = [
                    line.strip() for line in fh if line.strip()
                ]
        needs_symbols_reconcile = (
            removedTickers != []
            or addedTickers != []
            or existing_on_disk != [str(s) for s in w_symbolList]
        )
        if needs_symbols_reconcile:
            archive_symbol_file = fn_stem + str(datetime.date.today()) + ".txt"
            archive_symbols_file = os.path.join(
                symbol_folder, archive_symbol_file
            )
            _atomic_write_text(
                archive_symbols_file,
                "".join(f"{s}\n" for s in l_symbolList),
            )
            _atomic_write_text(
                symbols_file_path,
                "".join(f"{s}\n" for s in w_symbolList),
            )
        # except:
        #     ###
        #     ### something didn't wor. print message and return old list.
        #     ###
        #     print("\n\n\n")
        #     print("! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ")
        #     print(" Nasdaq sysmbols list did not get updated from web.")
        #     print(" ... check quotes_for_list_adjCloseVol.py in function 'get_Naz100List' ")
        #     print(" ... also check web at https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies")
        #     print("! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ")
        #     print("\n\n\n")

        #     symbolList = l_symbolList
        #     removedTickers = []
        #     addedTickers = []

    return w_symbolList, removedTickers, addedTickers


def is_last_trade_day_in_month() -> bool:
    from datetime import datetime, timedelta

    # Get the NYSE calendar
    nyse = mcal.get_calendar('NYSE')

    # Get today's date
    today = datetime.now().date()

    # Get the schedule for the current month
    current_month_schedule = nyse.schedule(
        start_date=today.replace(day=1),
        end_date=today.replace(day=28) + timedelta(days=4)
    )  # Ensure end_date is safely in the next month

    # Get the last trading day of the month
    last_trading_day = current_month_schedule.index[-1].date()

    # Check if today is the last trading day of the month
    is_last_trading_day_of_month = today == last_trading_day

    if is_last_trading_day_of_month:
        print("Today is the last trading day of the month.")
        last_day_of_month = True
    else:
        print("Today is not the last trading day of the month.")
        last_day_of_month = False

    return last_day_of_month