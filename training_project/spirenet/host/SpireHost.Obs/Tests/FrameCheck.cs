using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Independent C# reader of a frame (does not use FrameWriter / ObsEncoder internals): layout + directory + hashes,
/// pointer and CSR-slice bounds and ownership, canonical orders (VARS, ACTIONS, MAP, CELLS, multiset zones),
/// SEATS rows. The C# twin of py/spire/proto.frame_problems (schema 14.5), run on every frame of the self-test.
/// </summary>
public static class FrameCheck
{
    private static readonly int[] KeyCols =
    {
        CardC.Zone, CardC.Seat, CardC.CardId, CardC.UpgradeLevel, CardC.EnergyCost, CardC.CostFlags, CardC.EnergyCostColor,
        CardC.StarCost, CardC.StarCostColor, CardC.KeywordBits, CardC.EnchantId, CardC.EnchantAmount, CardC.EnchantStatus,
        CardC.AfflictionId, CardC.AfflictionAmount, CardC.ReplayCount, CardC.HandFlags, CardC.UnplayableReason, CardC.Aux,
    };

    public sealed class View
    {
        public int[] W = Array.Empty<int>();
        public int[] Rows = new int[16];
        public int[] Off = new int[16];
        public bool HasStructRef;
        public int StructRefRows;
        public int StructRefOff;
        public bool HasPubRun;
        public int PubRunRows;
        public int PubRunOff;
        public bool HasPubCardMeta;
        public int PubCardMetaRows;
        public int PubCardMetaOff;
        public bool HasPubFoePassive;
        public int PubFoePassiveRows;
        public int PubFoePassiveOff;
        public bool HasPubCardRowExtra;
        public int PubCardRowExtraRows;
        public int PubCardRowExtraOff;
        public bool HasPubMapNodeOdds;
        public int PubMapNodeOddsRows;
        public int PubMapNodeOddsOff;
        public bool HasPubParentMenu;
        public int PubParentMenuRows;
        public int PubParentMenuOff;

        public int Get(int t, int r, int c) => W[Off[t] + r * SchemaV1.NCols[t] + c];

        public int GetStructRef(int r, int c) => W[StructRefOff + r * SchemaX1.StructRefNCols + c];

        public int GetPubRun(int r, int c) => W[PubRunOff + r * SchemaX1.PubRunNCols + c];

        public int GetPubCardMeta(int r, int c) => W[PubCardMetaOff + r * SchemaX1.PubCardMetaNCols + c];

        public int GetPubFoePassive(int r, int c) => W[PubFoePassiveOff + r * SchemaX1.PubFoePassiveNCols + c];

        public int GetPubCardRowExtra(int r, int c) => W[PubCardRowExtraOff + r * SchemaX1.PubCardRowExtraNCols + c];

        public int GetPubMapNodeOdds(int r, int c) => W[PubMapNodeOddsOff + r * SchemaX1.PubMapNodeOddsNCols + c];

        public int GetPubParentMenu(int r, int c) => W[PubParentMenuOff + r * SchemaX1.PubParentMenuNCols + c];

        public int H(int i) => W[i];

        public int G(int i) => W[SchemaV1.GlobalOffsetWords + i];
    }

    public static List<string> Problems(ReadOnlySpan<byte> payload, out View v)
    {
        List<string> p = new List<string>();
        v = new View();
        if (payload.Length < SchemaV1.DataOffsetWords * 4 || payload.Length % 4 != 0)
        {
            p.Add("frame too short / unaligned");
            return p;
        }
        v.W = MemoryMarshal.Cast<byte, int>(payload).ToArray();
        int[] w = v.W;
        int nTables = w[Hd.NTables];
        if (w[Hd.Magic] != SchemaV1.FrameMagic || w[Hd.SchemaVersion] != 1 || nTables < SchemaV1.NTables || nTables > SchemaV1.NTables + 11 || w[Hd.GlobalLen] != 64)
        {
            p.Add("bad header");
        }
        if (w[Hd.FrameBytes] != payload.Length)
        {
            p.Add("frame_bytes mismatch");
        }
        int expect = SchemaV1.DataOffsetWords * 4;
        for (int t = 0; t < 16; t++)
        {
            int d = SchemaV1.DirOffsetWords + t * 5;
            if (w[d] != t || w[d + 2] != SchemaV1.NCols[t])
            {
                p.Add($"directory entry {t} malformed");
            }
            int n = w[d + 1];
            if (n < 0 || n > SchemaV1.MaxRows[t])
            {
                p.Add($"{SchemaV1.TableNames[t]}: n_rows {n}");
                n = Math.Max(0, Math.Min(n, SchemaV1.MaxRows[t]));
            }
            if (w[d + 3] != expect)
            {
                p.Add($"{SchemaV1.TableNames[t]}: offset {w[d + 3]} != {expect}");
            }
            v.Rows[t] = n;
            v.Off[t] = w[d + 3] / 4;
            int bytes = n * SchemaV1.NCols[t] * 4;
            if (w[d + 3] + bytes <= payload.Length)
            {
                uint h = FrameWriter.Fnv1a(payload.Slice(w[d + 3], bytes));
                if (unchecked((int)h) != w[d + 4])
                {
                    p.Add($"{SchemaV1.TableNames[t]}: hash mismatch");
                }
            }
            expect += bytes;
        }
        int trailerCount = Math.Max(0, nTables - SchemaV1.NTables);
        int prevTid = SchemaV1.NTables - 1;
        for (int ti = 0; ti < trailerCount; ti++)
        {
            if (expect + SchemaV1.DirStride * 4 > payload.Length)
            {
                p.Add($"trailer directory entry {ti} truncated");
                return p;
            }
            int d = expect / 4;
            int tid = w[d];
            int n = w[d + 1];
            int nc = w[d + 2];
            int offBytes = w[d + 3];
            int hash = w[d + 4];
            if (tid <= prevTid)
            {
                p.Add($"trailer table id {tid} not strictly ascending after {prevTid}");
            }
            prevTid = tid;
            (int wantCols, int maxRows, string tname) = tid switch
            {
                SchemaX1.ForecastTable => (SchemaX1.ForecastNCols, SchemaX1.ForecastMaxRows, "FORECAST"),
                SchemaX1.TurnTable => (SchemaX1.TurnNCols, SchemaX1.TurnMaxRows, "TURN"),
                SchemaX1.FoeTable => (SchemaX1.FoeNCols, SchemaX1.FoeMaxRows, "FOE"),
                SchemaX1.RouteTable => (SchemaX1.RouteNCols, SchemaX1.RouteMaxRows, "ROUTE"),
                SchemaX1.StructRefTable => (SchemaX1.StructRefNCols, SchemaX1.StructRefMaxRows, "STRUCT_REF"),
                SchemaX1.PubRunTable => (SchemaX1.PubRunNCols, SchemaX1.PubRunMaxRows, "PUB_RUN"),
                SchemaX1.PubCardMetaTable => (SchemaX1.PubCardMetaNCols, SchemaX1.PubCardMetaMaxRows, "PUB_CARD_META"),
                SchemaX1.PubFoePassiveTable => (SchemaX1.PubFoePassiveNCols, SchemaX1.PubFoePassiveMaxRows, "PUB_FOE_PASSIVE"),
                SchemaX1.PubCardRowExtraTable => (SchemaX1.PubCardRowExtraNCols, SchemaX1.PubCardRowExtraMaxRows, "PUB_CARD_ROW_EXTRA"),
                SchemaX1.PubMapNodeOddsTable => (SchemaX1.PubMapNodeOddsNCols, SchemaX1.PubMapNodeOddsMaxRows, "PUB_MAP_NODE_ODDS"),
                SchemaX1.PubParentMenuTable => (SchemaX1.PubParentMenuNCols, SchemaX1.PubParentMenuMaxRows, "PUB_PARENT_MENU"),
                _ => (-1, -1, $"TRAILER_{tid}"),
            };
            if (wantCols < 0 || nc != wantCols)
            {
                p.Add($"{tname}: malformed trailer directory (tid={tid}, ncols={nc})");
                return p;
            }
            if (n < 0 || n > maxRows)
            {
                p.Add($"{tname}: n_rows {n}");
                n = Math.Max(0, Math.Min(n, maxRows));
            }
            int wantOff = expect + SchemaV1.DirStride * 4;
            if (offBytes != wantOff)
            {
                p.Add($"{tname}: offset {offBytes} != {wantOff}");
            }
            int bytes = n * nc * 4;
            if (offBytes + bytes > payload.Length)
            {
                p.Add($"{tname}: data extends past frame end");
                return p;
            }
            uint h = FrameWriter.Fnv1a(payload.Slice(offBytes, bytes));
            if (unchecked((int)h) != hash)
            {
                p.Add($"{tname}: hash mismatch");
            }
            if (tid == SchemaX1.StructRefTable)
            {
                v.HasStructRef = true;
                v.StructRefRows = n;
                v.StructRefOff = offBytes / 4;
            }
            else if (tid == SchemaX1.PubRunTable)
            {
                v.HasPubRun = true;
                v.PubRunRows = n;
                v.PubRunOff = offBytes / 4;
            }
            else if (tid == SchemaX1.PubCardMetaTable)
            {
                v.HasPubCardMeta = true;
                v.PubCardMetaRows = n;
                v.PubCardMetaOff = offBytes / 4;
            }
            else if (tid == SchemaX1.PubFoePassiveTable)
            {
                v.HasPubFoePassive = true;
                v.PubFoePassiveRows = n;
                v.PubFoePassiveOff = offBytes / 4;
            }
            else if (tid == SchemaX1.PubCardRowExtraTable)
            {
                v.HasPubCardRowExtra = true;
                v.PubCardRowExtraRows = n;
                v.PubCardRowExtraOff = offBytes / 4;
            }
            else if (tid == SchemaX1.PubMapNodeOddsTable)
            {
                v.HasPubMapNodeOdds = true;
                v.PubMapNodeOddsRows = n;
                v.PubMapNodeOddsOff = offBytes / 4;
            }
            else if (tid == SchemaX1.PubParentMenuTable)
            {
                v.HasPubParentMenu = true;
                v.PubParentMenuRows = n;
                v.PubParentMenuOff = offBytes / 4;
            }
            expect = offBytes + bytes;
        }
        if (expect != payload.Length)
        {
            p.Add("table data does not end at frame end");
            return p;
        }
        int msg = w[Hd.MsgType];
        if (w[Hd.NActions] != v.Rows[T.Actions])
        {
            p.Add("n_actions != ACTIONS rows");
        }
        if (msg == MsgType.Obs && (v.Rows[T.Actions] == 0 || w[Hd.Result] != 0 || (w[Hd.Flags] & FrameFlag.Terminal) != 0))
        {
            p.Add("OBS frame without actions / with result / terminal flag");
        }
        if (msg == MsgType.Terminal && (v.Rows[T.Actions] != 0 || (w[Hd.Flags] & FrameFlag.Terminal) == 0))
        {
            p.Add("TERMINAL frame with actions / without terminal flag");
        }
        Pointers(v, p);
        Slices(v, p);
        Orders(v, p);
        if (v.HasStructRef)
        {
            CheckStructRefs(v, p);
        }
        if (v.HasPubRun || v.HasPubCardMeta || v.HasPubFoePassive || v.HasPubCardRowExtra || v.HasPubMapNodeOdds || v.HasPubParentMenu)
        {
            CheckPubInputsV2(v, p);
        }
        return p;
    }

    private static void CheckPubInputsV2(View v, List<string> p)
    {
        if (v.HasPubRun != v.HasPubCardMeta || v.HasPubRun != v.HasPubFoePassive || v.HasPubRun != v.HasPubCardRowExtra
            || v.HasPubRun != v.HasPubMapNodeOdds || v.HasPubRun != v.HasPubParentMenu)
        {
            p.Add("PUB_RUN / PUB_CARD_META / PUB_FOE_PASSIVE / PUB_CARD_ROW_EXTRA / PUB_MAP_NODE_ODDS / PUB_PARENT_MENU must appear together");
            return;
        }
        if (v.PubRunRows == 1)
        {
            int probSum = v.GetPubRun(0, PubRunC.UnkProbMonster)
                + v.GetPubRun(0, PubRunC.UnkProbElite)
                + v.GetPubRun(0, PubRunC.UnkProbTreasure)
                + v.GetPubRun(0, PubRunC.UnkProbShop)
                + v.GetPubRun(0, PubRunC.UnkProbEvent);
            if (probSum != 10000)
            {
                p.Add($"PUB_RUN unknown probs sum to {probSum} != 10000");
            }
            if (v.GetPubRun(0, PubRunC.RemovalsUsed) < 0 || v.GetPubRun(0, PubRunC.NextRemovalPrice) < 0)
            {
                p.Add("PUB_RUN negative removal count or price");
            }
        }
        for (int r = 0; r < v.PubCardMetaRows; r++)
        {
            int ot = v.GetPubCardMeta(r, PubCardMetaC.OwnerTable);
            int or = v.GetPubCardMeta(r, PubCardMetaC.OwnerRow);
            int role = v.GetPubCardMeta(r, PubCardMetaC.Role);
            int cid = v.GetPubCardMeta(r, PubCardMetaC.CardId);
            int cnt = v.GetPubCardMeta(r, PubCardMetaC.Count);
            if (ot < 0 || ot >= SchemaV1.NTables || or < 0 || or >= v.Rows[ot])
            {
                p.Add($"PUB_CARD_META[{r}] owner ({ot},{or}) out of range");
                return;
            }
            int expectedTable = role switch
            {
                PubCardMetaRole.HistoryCourseAttack or PubCardMetaRole.RelicStoredCard => T.Relics,
                PubCardMetaRole.PowerStolenCard or PubCardMetaRole.PowerNightmareCard => T.Powers,
                _ => -1,
            };
            if (expectedTable < 0 || ot != expectedTable)
            {
                p.Add($"PUB_CARD_META[{r}] invalid role {role} for owner table {ot}");
                return;
            }
            if (cid <= 0 || cnt < 1 || (role != PubCardMetaRole.RelicStoredCard && cnt != 1))
            {
                p.Add($"PUB_CARD_META[{r}] invalid card_id={cid} or count={cnt}");
                return;
            }
            if (r > 0)
            {
                int cmp = 0;
                for (int c = 0; c < PubCardMetaC.Count; c++)
                {
                    cmp = v.GetPubCardMeta(r - 1, c).CompareTo(v.GetPubCardMeta(r, c));
                    if (cmp != 0)
                    {
                        break;
                    }
                }
                if (cmp >= 0)
                {
                    p.Add("PUB_CARD_META not strictly ascending");
                    return;
                }
            }
        }
        for (int r = 0; r < v.PubFoePassiveRows; r++)
        {
            int or = v.GetPubFoePassive(r, PubFoePassiveC.OwnerRow);
            if (or < 0 || or >= v.Rows[T.Creatures])
            {
                p.Add($"PUB_FOE_PASSIVE[{r}] owner creature {or} out of range");
                return;
            }
            if (v.GetPubFoePassive(r, PubFoePassiveC.EndTurnPassiveDmg) < 0
                || v.GetPubFoePassive(r, PubFoePassiveC.NextTurnStartDmg) < 0
                || v.GetPubFoePassive(r, PubFoePassiveC.StuckArrows) < 0)
            {
                p.Add($"PUB_FOE_PASSIVE[{r}] negative passive damage or stuck arrows");
                return;
            }
        }
        for (int r = 0; r < v.PubCardRowExtraRows; r++)
        {
            int or = v.GetPubCardRowExtra(r, PubCardRowExtraC.OwnerCardRow);
            int retCnt = v.GetPubCardRowExtra(r, PubCardRowExtraC.ReturnsNextTurnCount);
            int msType = v.GetPubCardRowExtra(r, PubCardRowExtraC.MadScienceCardType);
            int msRider = v.GetPubCardRowExtra(r, PubCardRowExtraC.MadScienceRider);
            int varCnt = v.GetPubCardRowExtra(r, PubCardRowExtraC.VariantCount);
            int flg = v.GetPubCardRowExtra(r, PubCardRowExtraC.Flags);
            if (or < 0 || or >= v.Rows[T.Cards])
            {
                p.Add($"PUB_CARD_ROW_EXTRA[{r}] owner card {or} out of range");
                return;
            }
            if (retCnt < 0 || msType < 0 || msType > 6 || msRider < 0 || msRider > 9 || varCnt < 0)
            {
                p.Add($"PUB_CARD_ROW_EXTRA[{r}] invalid field values ({retCnt},{msType},{msRider},{varCnt})");
                return;
            }
            if ((flg & PubCardRowExtraFlag.IsMadScience) != 0 && varCnt < 1)
            {
                p.Add($"PUB_CARD_ROW_EXTRA[{r}] IsMadScience row must have VariantCount >= 1");
                return;
            }
            if ((flg & PubCardRowExtraFlag.HasReturnsNextTurn) != 0 && retCnt < 1)
            {
                p.Add($"PUB_CARD_ROW_EXTRA[{r}] HasReturnsNextTurn row must have ReturnsNextTurnCount >= 1");
                return;
            }
            if (r > 0)
            {
                int cmp = v.GetPubCardRowExtra(r - 1, PubCardRowExtraC.OwnerCardRow).CompareTo(or);
                if (cmp == 0) cmp = v.GetPubCardRowExtra(r - 1, PubCardRowExtraC.MadScienceCardType).CompareTo(msType);
                if (cmp == 0) cmp = v.GetPubCardRowExtra(r - 1, PubCardRowExtraC.MadScienceRider).CompareTo(msRider);
                if (cmp >= 0)
                {
                    p.Add("PUB_CARD_ROW_EXTRA not strictly ascending");
                    return;
                }
            }
        }
        for (int r = 0; r < v.PubMapNodeOddsRows; r++)
        {
            int or = v.GetPubMapNodeOdds(r, PubMapNodeOddsC.OwnerMapNodeRow);
            if (or < 0 || or >= v.Rows[T.MapNodes])
            {
                p.Add($"PUB_MAP_NODE_ODDS[{r}] owner map node {or} out of range");
                return;
            }
            int pSum = v.GetPubMapNodeOdds(r, PubMapNodeOddsC.ProbMonster)
                + v.GetPubMapNodeOdds(r, PubMapNodeOddsC.ProbElite)
                + v.GetPubMapNodeOdds(r, PubMapNodeOddsC.ProbTreasure)
                + v.GetPubMapNodeOdds(r, PubMapNodeOddsC.ProbShop)
                + v.GetPubMapNodeOdds(r, PubMapNodeOddsC.ProbEvent);
            if (pSum != 10000)
            {
                p.Add($"PUB_MAP_NODE_ODDS[{r}] probs sum {pSum} != 10000");
                return;
            }
            int fl = v.GetPubMapNodeOdds(r, PubMapNodeOddsC.Flags);
            if ((fl & ~0x1F) != 0)
            {
                p.Add($"PUB_MAP_NODE_ODDS[{r}] invalid flags {fl}");
                return;
            }
            if (r > 0 && v.GetPubMapNodeOdds(r - 1, PubMapNodeOddsC.OwnerMapNodeRow) >= or)
            {
                p.Add("PUB_MAP_NODE_ODDS not strictly ascending");
                return;
            }
        }
        for (int r = 0; r < v.PubParentMenuRows; r++)
        {
            int pk = v.GetPubParentMenu(r, PubParentMenuC.ParentKind);
            int ik = v.GetPubParentMenu(r, PubParentMenuC.ItemKind);
            int vc = v.GetPubParentMenu(r, PubParentMenuC.VocabCat);
            int vid = v.GetPubParentMenu(r, PubParentMenuC.VocabId);
            int pr = v.GetPubParentMenu(r, PubParentMenuC.Price);
            int am = v.GetPubParentMenu(r, PubParentMenuC.Amount);
            int fl = v.GetPubParentMenu(r, PubParentMenuC.Flags);
            int sp = v.GetPubParentMenu(r, PubParentMenuC.SlotPos);
            if (ik < 1 || ik > 9 || vc < 0 || vc > 4 || (vc == 0 ? vid != 0 : vid <= 0) || pr < -1 || am < -1 || (fl & ~0xF) != 0 || sp < 0 || sp > 63)
            {
                p.Add($"PUB_PARENT_MENU[{r}] invalid values pk={pk} ik={ik} vc={vc} vid={vid} pr={pr} am={am} fl={fl} sp={sp}");
                return;
            }
            if (r > 0)
            {
                int cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.ParentKind).CompareTo(pk);
                if (cmp == 0) cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.ItemKind).CompareTo(ik);
                if (cmp == 0) cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.SlotPos).CompareTo(sp);
                if (cmp == 0) cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.VocabCat).CompareTo(vc);
                if (cmp == 0) cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.VocabId).CompareTo(vid);
                if (cmp == 0) cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.Price).CompareTo(pr);
                if (cmp == 0) cmp = v.GetPubParentMenu(r - 1, PubParentMenuC.Amount).CompareTo(am);
                if (cmp >= 0)
                {
                    p.Add("PUB_PARENT_MENU not strictly ascending");
                    return;
                }
            }
        }
    }

    private static void CheckStructRefs(View v, List<string> p)
    {
        for (int r = 0; r < v.StructRefRows; r++)
        {
            int ot = v.GetStructRef(r, StructRefC.OwnerTable);
            int or = v.GetStructRef(r, StructRefC.OwnerRow);
            int role = v.GetStructRef(r, StructRefC.Role);
            int vid = v.GetStructRef(r, StructRefC.VocabId);
            int upg = v.GetStructRef(r, StructRefC.UpgradeLevel);
            int ench = v.GetStructRef(r, StructRefC.EnchantId);
            int cnt = v.GetStructRef(r, StructRefC.Count);
            if (ot < 0 || ot >= SchemaV1.NTables || or < 0 || or >= v.Rows[ot])
            {
                p.Add($"STRUCT_REF[{r}] owner ({ot},{or}) out of range");
                return;
            }
            int expectedTable = role switch
            {
                StructRefRole.OptionRewardCardType or StructRefRole.OptionCharacter
                    or StructRefRole.EventLoseRelic or StructRefRole.EventGainRelic => T.Options,
                StructRefRole.RelicCharacter or StructRefRole.RelicStoredCard => T.Relics,
                StructRefRole.PowerCard => T.Powers,
                _ => -1,
            };
            if (expectedTable < 0)
            {
                p.Add($"STRUCT_REF[{r}] unknown role {role}");
                return;
            }
            if (ot != expectedTable)
            {
                p.Add($"STRUCT_REF[{r}] role {role} owner table {ot} != {expectedTable}");
                return;
            }
            if (vid <= 0)
            {
                p.Add($"STRUCT_REF[{r}] invalid vocab_id {vid}");
                return;
            }
            bool cardRole = role == StructRefRole.PowerCard || role == StructRefRole.RelicStoredCard;
            if (upg < 0 || ench < 0 || (!cardRole && (upg != 0 || ench != 0)))
            {
                p.Add($"STRUCT_REF[{r}] invalid upgrade/enchant ({upg},{ench}) for role {role}");
                return;
            }
            if (cnt < 1 || (role != StructRefRole.RelicStoredCard && cnt != 1))
            {
                p.Add($"STRUCT_REF[{r}] invalid count {cnt} for role {role}");
                return;
            }
            if (r > 0)
            {
                int cmp = 0;
                for (int c = 0; c < StructRefC.Count; c++)
                {
                    cmp = v.GetStructRef(r - 1, c).CompareTo(v.GetStructRef(r, c));
                    if (cmp != 0)
                    {
                        break;
                    }
                }
                if (cmp >= 0)
                {
                    p.Add("STRUCT_REF not strictly ascending");
                    return;
                }
            }
        }
    }

    private static void Ptr(View v, List<string> p, int t, int col, int target, bool allowNull = true)
    {
        for (int r = 0; r < v.Rows[t]; r++)
        {
            int x = v.Get(t, r, col);
            if (x == -1 && allowNull)
            {
                continue;
            }
            if (x < 0 || x >= v.Rows[target])
            {
                p.Add($"{SchemaV1.TableNames[t]}[{r}].{col} -> {x} outside {SchemaV1.TableNames[target]}");
                return;
            }
        }
    }

    private static void Pointers(View v, List<string> p)
    {
        Ptr(v, p, T.Seats, SeatC.CreatureRow, T.Creatures);
        Ptr(v, p, T.Cards, CardC.LinkRow, T.Cards);
        Ptr(v, p, T.Vars, VarC.TargetRow, T.Creatures);
        Ptr(v, p, T.Powers, PowerC.OwnerRow, T.Creatures, false);
        Ptr(v, p, T.Powers, PowerC.ApplierRow, T.Creatures);
        Ptr(v, p, T.Intents, IntentC.OwnerRow, T.Creatures, false);
        Ptr(v, p, T.MapEdges, MapEdgeC.From, T.MapNodes, false);
        Ptr(v, p, T.MapEdges, MapEdgeC.To, T.MapNodes, false);
        Ptr(v, p, T.Actions, ActionC.TgtRow, T.Creatures);
        Dyn(v, p, T.Vars, VarC.OwnerTable, VarC.OwnerRow);
        Dyn(v, p, T.Options, OptionC.RefTable, OptionC.RefRow);
        Dyn(v, p, T.Refs, RefC.OwnerTable, RefC.OwnerRow);
        Dyn(v, p, T.Refs, RefC.EntTable, RefC.EntRow);
        Dyn(v, p, T.Actions, ActionC.SrcTable, ActionC.SrcRow);
    }

    private static void Dyn(View v, List<string> p, int t, int tcol, int rcol)
    {
        for (int r = 0; r < v.Rows[t]; r++)
        {
            int tt = v.Get(t, r, tcol), rr = v.Get(t, r, rcol);
            if (tt == -1)
            {
                continue;
            }
            if (tt < 0 || tt >= 16 || rr < 0 || rr >= v.Rows[tt])
            {
                p.Add($"{SchemaV1.TableNames[t]}[{r}] dynamic pointer ({tt},{rr}) out of range");
                return;
            }
        }
    }

    private static void Slices(View v, List<string> p)
    {
        (int owner, int off, int cnt, int child, int ownRow, int ownTab)[] specs =
        {
            (T.Cards, CardC.VarOff, CardC.VarCnt, T.Vars, VarC.OwnerRow, VarC.OwnerTable),
            (T.Creatures, CreatureC.PowerOff, CreatureC.PowerCnt, T.Powers, PowerC.OwnerRow, -1),
            (T.Creatures, CreatureC.IntentOff, CreatureC.IntentCnt, T.Intents, IntentC.OwnerRow, -1),
            (T.Powers, PowerC.VarOff, PowerC.VarCnt, T.Vars, VarC.OwnerRow, VarC.OwnerTable),
            (T.Relics, RelicC.VarOff, RelicC.VarCnt, T.Vars, VarC.OwnerRow, VarC.OwnerTable),
            (T.Potions, PotionC.VarOff, PotionC.VarCnt, T.Vars, VarC.OwnerRow, VarC.OwnerTable),
            (T.Options, OptionC.VarOff, OptionC.VarCnt, T.Vars, VarC.OwnerRow, VarC.OwnerTable),
            (T.Options, OptionC.RefOff, OptionC.RefCnt, T.Refs, RefC.OwnerRow, RefC.OwnerTable),
        };
        Dictionary<int, int[]> claimed = new Dictionary<int, int[]>
        {
            [T.Vars] = new int[v.Rows[T.Vars]],
            [T.Powers] = new int[v.Rows[T.Powers]],
            [T.Intents] = new int[v.Rows[T.Intents]],
            [T.Refs] = new int[v.Rows[T.Refs]],
        };
        foreach (var s in specs)
        {
            for (int r = 0; r < v.Rows[s.owner]; r++)
            {
                int off = v.Get(s.owner, r, s.off), cnt = v.Get(s.owner, r, s.cnt);
                if (cnt == 0)
                {
                    if (off != -1)
                    {
                        p.Add($"{SchemaV1.TableNames[s.owner]}[{r}] cnt 0 with off {off}");
                    }
                    continue;
                }
                if (cnt < 0 || off < 0 || off + cnt > v.Rows[s.child])
                {
                    p.Add($"{SchemaV1.TableNames[s.owner]}[{r}] slice out of bounds");
                    continue;
                }
                for (int k = off; k < off + cnt; k++)
                {
                    claimed[s.child][k]++;
                    if (v.Get(s.child, k, s.ownRow) != r || (s.ownTab >= 0 && v.Get(s.child, k, s.ownTab) != s.owner))
                    {
                        p.Add($"{SchemaV1.TableNames[s.child]}[{k}] does not name its owner {SchemaV1.TableNames[s.owner]}[{r}]");
                        break;
                    }
                }
            }
        }
        foreach (var kv in claimed)
        {
            for (int k = 0; k < kv.Value.Length; k++)
            {
                if (kv.Value[k] != 1)
                {
                    p.Add($"{SchemaV1.TableNames[kv.Key]}[{k}] claimed {kv.Value[k]} times");
                    break;
                }
            }
        }
    }

    private static int CompareRows(View v, int t, int a, int b, int[] cols)
    {
        foreach (int c in cols)
        {
            int k = v.Get(t, a, c).CompareTo(v.Get(t, b, c));
            if (k != 0)
            {
                return k;
            }
        }
        return 0;
    }

    private static void Orders(View v, List<string> p)
    {
        int[] varKey = { VarC.OwnerTable, VarC.OwnerRow, VarC.TargetRow, VarC.VarId };
        for (int r = 1; r < v.Rows[T.Vars]; r++)
        {
            if (CompareRows(v, T.Vars, r - 1, r, varKey) >= 0)
            {
                p.Add("VARS not strictly ascending");
                break;
            }
        }
        int[] actKey = { 0, 1, 2, 3, 4, 5 };
        for (int r = 1; r < v.Rows[T.Actions]; r++)
        {
            if (CompareRows(v, T.Actions, r - 1, r, actKey) >= 0)
            {
                p.Add("ACTIONS not strictly ascending");
                break;
            }
        }
        int[] edgeKey = { 0, 1 };
        for (int r = 1; r < v.Rows[T.MapEdges]; r++)
        {
            if (CompareRows(v, T.MapEdges, r - 1, r, edgeKey) >= 0)
            {
                p.Add("MAP_EDGES not strictly ascending");
                break;
            }
        }
        int nodes = v.Rows[T.MapNodes];
        int lastRegular = -1;
        bool bossSeen = false;
        for (int r = 0; r < nodes; r++)
        {
            bool boss = (v.Get(T.MapNodes, r, MapNodeC.Flags) & (MapNodeFlag.Boss | MapNodeFlag.SecondBoss)) != 0;
            if (boss)
            {
                bossSeen = true;
                continue;
            }
            if (bossSeen)
            {
                p.Add("MAP_NODES: boss nodes not last");
                break;
            }
            if (lastRegular >= 0 && CompareRows(v, T.MapNodes, lastRegular, r, new[] { 0, 1 }) >= 0)
            {
                p.Add("MAP_NODES not ascending");
                break;
            }
            lastRegular = r;
        }
        for (int r = 1; r < v.Rows[T.Cells]; r++)
        {
            if (CompareRows(v, T.Cells, r - 1, r, new[] { CellC.Y, CellC.X }) >= 0)
            {
                p.Add("CELLS not ascending");
                break;
            }
        }
        int seats = v.Rows[T.Seats];
        int msg = v.H(Hd.MsgType);
        if (msg != MsgType.Error && seats != v.G(Gl.NSeats))
        {
            p.Add("SEATS rows != n_seats");
        }
        for (int s = 0; s < seats; s++)
        {
            if (v.Get(T.Seats, s, SeatC.Seat) != s)
            {
                p.Add("SEATS not in seat order");
            }
        }
        for (int r = 0; r < v.Rows[T.Actions]; r++)
        {
            int seat = v.Get(T.Actions, r, ActionC.Seat);
            if (seat < 0 || seat >= seats)
            {
                p.Add("ACTIONS seat out of range");
                break;
            }
        }
        // multiset zones: strictly ascending content keys per (zone, seat).
        // Zone.Draw may additionally start with publicly known position rows (pos >= 0, count == 1, strictly ascending pos < DRAW_COUNT[seat])
        // before its pos == -1 multiset suffix (ResetFlag.KnownDrawPositions).
        Dictionary<long, int> last = new Dictionary<long, int>();
        Dictionary<int, int> lastDrawPos = new Dictionary<int, int>();
        HashSet<int> drawSawMultiset = new HashSet<int>();
        for (int r = 0; r < v.Rows[T.Cards]; r++)
        {
            int zone = v.Get(T.Cards, r, CardC.Zone);
            int seat = v.Get(T.Cards, r, CardC.Seat);
            int pos = v.Get(T.Cards, r, CardC.Pos);
            int count = v.Get(T.Cards, r, CardC.Count);
            if (zone == Zone.Draw && pos >= 0)
            {
                if (count != 1)
                {
                    p.Add($"CARDS[{r}] known Zone.Draw row with count != 1 ({count})");
                }
                if (seat >= 0 && seat < seats)
                {
                    int drawCnt = v.Get(T.Seats, seat, SeatC.DrawCount);
                    if (pos >= drawCnt)
                    {
                        p.Add($"CARDS[{r}] known Zone.Draw pos {pos} >= DRAW_COUNT {drawCnt}");
                    }
                }
                if (drawSawMultiset.Contains(seat))
                {
                    p.Add($"CARDS[{r}] known Zone.Draw row (pos={pos}) appears after pos=-1 multiset row for seat {seat}");
                }
                if (lastDrawPos.TryGetValue(seat, out int prevPos) && pos <= prevPos)
                {
                    p.Add($"CARDS[{r}] known Zone.Draw pos {pos} not strictly ascending after {prevPos} for seat {seat}");
                }
                lastDrawPos[seat] = pos;
                continue;
            }
            bool dedup = zone is Zone.Draw or Zone.Discard or Zone.Exhaust or Zone.Deck || (zone == Zone.Choice && pos == -1);
            if (!dedup)
            {
                continue;
            }
            if (zone == Zone.Draw)
            {
                drawSawMultiset.Add(seat);
            }
            if (count < 1 || pos != -1)
            {
                p.Add($"CARDS[{r}] multiset row with count < 1 or pos != -1");
            }
            long g = ((long)zone << 32) | (uint)seat;
            if (last.TryGetValue(g, out int prev) && CompareCardKeys(v, prev, r) >= 0)
            {
                p.Add($"CARDS[{r}] multiset zone {zone} not strictly ascending");
            }
            last[g] = r;
        }
    }

    private static List<int> CardKey(View v, int r)
    {
        List<int> k = new List<int>(40);
        foreach (int c in KeyCols)
        {
            k.Add(v.Get(T.Cards, r, c));
        }
        int off = v.Get(T.Cards, r, CardC.VarOff), cnt = v.Get(T.Cards, r, CardC.VarCnt);
        for (int i = 0; i < cnt; i++)
        {
            int vr = off + i; // VARS rows of one owner are already sorted by (target_row, var_id)
            k.Add(v.Get(T.Vars, vr, VarC.VarId));
            k.Add(v.Get(T.Vars, vr, VarC.TargetRow));
            k.Add(v.Get(T.Vars, vr, VarC.Shown));
            k.Add(v.Get(T.Vars, vr, VarC.Base));
            k.Add(v.Get(T.Vars, vr, VarC.Enchanted));
            k.Add(v.Get(T.Vars, vr, VarC.Flags));
        }
        return k;
    }

    private static int CompareCardKeys(View v, int a, int b)
    {
        List<int> x = CardKey(v, a), y = CardKey(v, b);
        for (int i = 0; i < Math.Min(x.Count, y.Count); i++)
        {
            int c = x[i].CompareTo(y[i]);
            if (c != 0)
            {
                return c;
            }
        }
        return x.Count.CompareTo(y.Count);
    }
}
