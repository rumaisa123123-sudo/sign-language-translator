using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;

static class LiveMode
{
    static string? FindResultsFile()
    {
        DirectoryInfo? folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (folder != null)
        {
            string shared = Path.Combine(folder.FullName, "shared");
            if (Directory.Exists(shared)) return Path.Combine(shared, "results.txt");
            folder = folder.Parent;
        }
        return null;
    }

    public static void Run(List<string> words)
    {
        string? path = FindResultsFile();
        if (path == null) { Console.WriteLine("Could not find the shared folder."); return; }
        if (!File.Exists(path)) File.WriteAllText(path, "");

        long lastPosition = 0;
        Queue<char> incoming = new Queue<char>();   // letters waiting, in order
        Stack<char> word = new Stack<char>();       // the word built so far

        Console.WriteLine("Watching " + path + "  (press Ctrl+C to stop)");
        while (true)
        {
            // FileShare.ReadWrite lets Python keep writing while we read
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            {
                if (fs.Length < lastPosition) { lastPosition = 0; word.Clear(); }  // Python restarted
                fs.Seek(lastPosition, SeekOrigin.Begin);
                using var reader = new StreamReader(fs);
                string? line;
                while ((line = reader.ReadLine()) != null)
                {
                    line = line.Trim().ToLower();
                    if (line == "back" && word.Count > 0) word.Pop();
                    else if (line == "clear") word.Clear();
                    else if (line.Length > 0) incoming.Enqueue(line[0]);
                }
                lastPosition = fs.Length;
            }

            while (incoming.Count > 0)
            {
                word.Push(incoming.Dequeue());
                string current = new string(word.Reverse().ToArray());
                List<string> suggestions = Program.Suggest(words, current);
                Console.WriteLine("Word so far: " + current);
                Console.WriteLine("  Suggestions: " + (suggestions.Count == 0 ? "none" : string.Join(", ", suggestions)));
            }
            Thread.Sleep(200);
        }
    }
}